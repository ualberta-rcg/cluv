"""Optional LLM advisor (e.g. Aleph) for dirty-cluv cluster selection.

Features strict per-cluster scoring (0–10), 6 hard Pydantic + consistency
invariants (rejecting hallucinated/eliminated clusters or self-contradictory
picks), and an automatic validation-guided retry loop (up to 3 attempts) with
clean fallback to the deterministic ranker.

Configured strictly via environment variables or a local env file (zero hardcoded
hostnames/keys in the repository):
  CLUV_ADVISOR_URL          OpenAI-compatible base (`https://host`, `https://host/v1`, or full `/chat/completions`)
  CLUV_ADVISOR_API_KEY      Bearer token (optional if using KEY_FILE or ENV_FILE)
  CLUV_ADVISOR_API_KEY_FILE Path to a chmod-600 file holding the bearer token
  CLUV_ADVISOR_ENV_FILE     Path to a `KEY=VALUE` env file (auto-checks `~/.aleph_tyk.env`
                            for `ALEPH_API_URL` and `TYK_KEY` if present; origin-pinned!)
  CLUV_ADVISOR_MODEL        Model name (default: 'gemma-4-26b-a4b')
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import urllib.parse
import urllib.request
from typing import Callable

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from cluv.cli.selector import CandidateScore

logger = logging.getLogger(__name__)


class AdvisorClusterScore(BaseModel):
    """Per-cluster score returned by the advisor."""

    model_config = ConfigDict(extra="forbid")

    index: int
    cluster: str
    score: float = Field(ge=0.0, le=10.0)
    reason: str = Field(min_length=1)


class AdvisorResponse(BaseModel):
    """Strict structured response required from the LLM advisor."""

    model_config = ConfigDict(extra="forbid")

    scores: list[AdvisorClusterScore]
    chosen_index: int
    summary: str = Field(min_length=1)
    tip: str | None = None

    def score_for(self, index: int) -> AdvisorClusterScore | None:
        return next((s for s in self.scores if s.index == index), None)


# Back-compat alias
AdvisorDecision = AdvisorResponse


def parse_env_file(path: str) -> dict[str, str]:
    """Parse a simple `KEY=VALUE` env file (e.g. PAM-managed `~/.aleph_tyk.env`).

    Ignores comments and blank lines; strips optional surrounding quotes.
    Never logs values.
    """
    out: dict[str, str] = {}
    try:
        with open(os.path.expanduser(path)) as fh:
            for line in fh:
                s = line.strip()
                if not s or s.startswith("#") or "=" not in s:
                    continue
                if s.startswith("export "):
                    s = s[len("export ") :].strip()
                k, _, v = s.partition("=")
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k:
                    out[k] = v
    except OSError:
        return {}
    return out


def _origin(url: str) -> tuple[str, str]:
    p = urllib.parse.urlparse(url)
    return (p.scheme.lower(), p.netloc.lower())


def resolve_advisor_config(env_file: str | None = None) -> tuple[str, str, str]:
    """Resolve `(url, api_key, model)` with strict origin-pinning for `~/.aleph_tyk.env`.

    Security invariant: a `TYK_KEY` auto-loaded from `~/.aleph_tyk.env` is ONLY
    attached when the resolved URL matches the exact `(scheme, netloc)` origin of
    `ALEPH_API_URL` from that same file. Never logs keys.
    """
    file_vars: dict[str, str] = {}
    candidate_env_file = (
        env_file
        or os.environ.get("CLUV_ADVISOR_ENV_FILE", "").strip()
        or os.path.expanduser("~/.aleph_tyk.env")
    )
    if candidate_env_file and os.path.isfile(os.path.expanduser(candidate_env_file)):
        file_vars = parse_env_file(candidate_env_file)

    file_url = (
        file_vars.get("CLUV_ADVISOR_URL", "").strip()
        or file_vars.get("ALEPH_API_URL", "").strip()
    )
    url = (
        os.environ.get("CLUV_ADVISOR_URL", "").strip()
        or os.environ.get("ALEPH_API_URL", "").strip()
        or file_url
    )

    api_key = os.environ.get("CLUV_ADVISOR_API_KEY", "").strip()
    if not api_key:
        key_file = os.environ.get("CLUV_ADVISOR_API_KEY_FILE", "").strip()
        if key_file:
            try:
                with open(os.path.expanduser(key_file)) as fh:
                    api_key = fh.read().strip()
            except OSError as exc:
                logger.warning("Could not read CLUV_ADVISOR_API_KEY_FILE (%s).", exc)
    if not api_key and url and file_url and _origin(url) == _origin(file_url):
        api_key = (
            file_vars.get("CLUV_ADVISOR_API_KEY", "").strip()
            or file_vars.get("TYK_KEY", "").strip()
        )

    model = (
        os.environ.get("CLUV_ADVISOR_MODEL", "").strip()
        or file_vars.get("CLUV_ADVISOR_MODEL", "").strip()
        or "gemma-4-26b-a4b"
    )
    return url, api_key, model


def _normalize_completions_url(url: str) -> str:
    endpoint = url.rstrip("/")
    if endpoint.endswith("/chat/completions"):
        return endpoint
    if endpoint.endswith("/v1"):
        return f"{endpoint}/chat/completions"
    return f"{endpoint}/v1/chat/completions"


def _extract_json_object(text: str) -> dict:
    """Parse JSON even if a model wraps it in ```json ... ``` fences."""
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end != -1 and end >= start:
        s = s[start : end + 1]
    obj = json.loads(s)
    if not isinstance(obj, dict):
        raise ValueError("top-level JSON must be an object")
    return obj


def build_advisor_payload(
    survivors: list[CandidateScore],
    eliminated: list[CandidateScore],
    data_dir_gib: float = 0.0,
) -> dict:
    """Build a compact, PII-free JSON summary of candidates for the advisor."""
    surv_rows = []
    for idx, cs in enumerate(survivors):
        surv_rows.append(
            {
                "index": idx,
                "cluster": cs.submission.cluster,
                "is_home_cluster": cs.is_home_cluster,
                "whole_node_only": cs.whole_node_only,
                "node_fill_pct": round(cs.node_fill_pct, 1) if cs.node_fill_pct is not None else None,
                "account_class": cs.fairshare.account_class if cs.fairshare else cs.request.account_class,
                "waking_def": cs.fairshare.waking_def if cs.fairshare else False,
                "scaled_levelfs": round(cs.fairshare.scaled_levelfs, 3) if cs.fairshare else None,
                "percent_use": cs.fairshare.percent_use if cs.fairshare else None,
                "usable_gpus": cs.usable_gpus,
                "eligible_nodes": cs.eligible_nodes,
                "eligible_gpus": cs.eligible_gpus,
                "job_cluster_fraction_pct": round(cs.job_cluster_fraction * 100.0, 1),
                "competing_jobs": cs.competing_jobs,
                "rank_in_competing": cs.rank_in_competing,
                "rank_pct": round(cs.rank_pct, 1) if cs.rank_pct is not None else None,
                "running_nodes": cs.running_nodes,
                "nodes_free_3h": cs.nodes_free_3h,
                "gpus_free_3h": cs.gpus_free_3h,
                "long_running_lock_pct": round(cs.long_running_lock_pct, 1) if cs.long_running_lock_pct is not None else None,
                "own_pending": cs.own_pending,
                "scratch_free_gib": round(cs.scratch_free_gib, 1) if cs.scratch_free_gib is not None else None,
                "deterministic_score": cs.score,
                "reasons": cs.reasons,
            }
        )
    elim_rows = [
        {"cluster": cs.submission.cluster, "reason": cs.eliminated_reason}
        for cs in eliminated
    ]
    req = survivors[0].request if survivors else None
    return {
        "job_request": {
            "gpu_model": req.gpu_model if req else None,
            "gpu_count": req.gpu_count if req else 0,
            "cpus": req.cpus if req else 1,
            "nodes": req.nodes if req else 1,
            "walltime_hr": round(req.walltime_sec / 3600.0, 2) if (req and req.walltime_sec) else None,
            "data_dir_gib": round(data_dir_gib, 2),
        },
        "survivors": surv_rows,
        "eliminated": elim_rows,
    }


def validate_advisor_response(
    raw_text: str,
    expected_clusters: list[str],
) -> AdvisorResponse:
    """Parse and validate LLM output against all 6 hard invariants.

    Raises ValueError with an actionable message suitable for retry feedback.
    """
    try:
        parsed_dict = _extract_json_object(raw_text)
    except Exception as exc:
        raise ValueError(f"Invalid JSON: {exc}") from exc

    try:
        resp = AdvisorResponse.model_validate(parsed_dict)
    except ValidationError as exc:
        raise ValueError(f"Schema validation error: {exc.errors()[0]['msg']} at {exc.errors()[0]['loc']}") from exc

    n = len(expected_clusters)
    if len(resp.scores) != n:
        raise ValueError(f"Expected exactly {n} entries in `scores`, got {len(resp.scores)}.")

    seen_indices: set[int] = set()
    by_idx: dict[int, AdvisorClusterScore] = {}
    for entry in resp.scores:
        if entry.index < 0 or entry.index >= n:
            raise ValueError(f"Score index {entry.index} out of valid range 0..{n - 1}.")
        if entry.index in seen_indices:
            raise ValueError(f"Duplicate score entry for index {entry.index}.")
        seen_indices.add(entry.index)
        expected_name = expected_clusters[entry.index]
        if entry.cluster != expected_name:
            raise ValueError(
                f"Index {entry.index} must have cluster='{expected_name}', got '{entry.cluster}'."
            )
        if not math.isfinite(entry.score) or not (0.0 <= entry.score <= 10.0):
            raise ValueError(f"Score {entry.score} for '{entry.cluster}' must be in [0.0, 10.0].")
        if not entry.reason.strip():
            raise ValueError(f"Empty reason for '{entry.cluster}'.")
        by_idx[entry.index] = entry

    if resp.chosen_index not in by_idx:
        raise ValueError(f"chosen_index {resp.chosen_index} is not in 0..{n - 1}.")

    max_score = max(s.score for s in resp.scores)
    chosen_score = by_idx[resp.chosen_index].score
    if chosen_score < max_score - 0.01:
        best_idx = max(resp.scores, key=lambda s: s.score).index
        raise ValueError(
            f"Self-contradiction: chosen_index={resp.chosen_index} has score {chosen_score:.2f} "
            f"which is lower than index {best_idx} ({max_score:.2f}). chosen_index must match the highest score."
        )

    if not resp.summary.strip():
        raise ValueError("`summary` must be non-empty.")

    return resp


def _build_system_prompt(expected_clusters: list[str]) -> str:
    idx_list = ", ".join(f"{i}='{c}'" for i, c in enumerate(expected_clusters))
    return (
        "You are an HPC Slurm cluster placement advisor. You are given a JSON payload with "
        "`job_request`, `survivors` (viable clusters), and `eliminated` (DO NOT select these). "
        "Score EVERY cluster in `survivors` from 0.0 to 10.0 based on: "
        "(1) fairshare (`scaled_levelfs`, `account_class`, and note `waking_def=true` means a sleeping "
        "default account with 0% recent usage that wakes at top default priority!), "
        "(2) cluster size & impact (`eligible_nodes`, avoid high `job_cluster_fraction_pct` that swamps tiny clusters), "
        "(3) competing queue rank (`rank_in_competing` / `competing_jobs`, `rank_pct`), "
        "(4) running-job turnover (`gpus_free_3h`/`nodes_free_3h`, penalize high `long_running_lock_pct`), "
        "(5) `usable_gpus`, `whole_node_only` waste (`node_fill_pct`), and home-cluster data locality (`data_dir_gib`, `is_home_cluster`). "
        f"Valid survivor indices are: {idx_list}. "
        "Return ONLY a single raw JSON object (no markdown fences, no extra keys) matching:\n"
        '{"scores": [{"index": 0, "cluster": "<exact_name>", "score": 8.5, "reason": "<short reason>"}], '
        '"chosen_index": <index with highest score>, '
        '"summary": "<1-2 concise sentences>", '
        '"tip": "<optional job-shape tip or null>"}'
    )


def _http_chat_completion(
    endpoint: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    timeout: float,
) -> str:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    attempts = [
        {
            "model": model,
            "temperature": 0.1,
            "reasoning_effort": "none",
            "max_tokens": 700,
            "response_format": {"type": "json_object"},
            "messages": messages,
        },
        {
            "model": model,
            "temperature": 0.1,
            "max_tokens": 700,
            "messages": [
                {
                    "role": "user",
                    "content": "\n\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages),
                }
            ],
        },
    ]

    last_err: Exception | None = None
    for body_dict in attempts:
        body = json.dumps(body_dict).encode("utf-8")
        req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = json.load(resp)
            return str(raw["choices"][0]["message"]["content"])
        except Exception as exc:
            last_err = exc
    raise last_err or RuntimeError("advisor HTTP request failed")


def call_advisor_with_retries(
    payload: dict,
    expected_clusters: list[str],
    *,
    chat_fn: Callable[[list[dict[str, str]]], str],
    max_attempts: int = 3,
) -> tuple[AdvisorResponse, int]:
    """Run advisor with validation-guided retries. Returns `(AdvisorResponse, attempts_used)`."""
    messages: list[dict[str, str]] = [
        {"role": "system", "content": _build_system_prompt(expected_clusters)},
        {"role": "user", "content": json.dumps(payload)},
    ]
    last_err: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        raw_text = chat_fn(messages)
        try:
            resp = validate_advisor_response(raw_text, expected_clusters)
            return resp, attempt
        except ValueError as exc:
            last_err = exc
            logger.warning("Advisor attempt %d/%d failed validation: %s", attempt, max_attempts, exc)
            messages.append({"role": "assistant", "content": raw_text})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Your previous response failed validation: {exc}\n"
                        "Fix the error and return ONLY the valid JSON object matching the exact schema."
                    ),
                }
            )
    raise ValueError(f"Advisor failed validation after {max_attempts} attempts: {last_err}")


def _call_advisor_sync(
    url: str,
    api_key: str,
    model: str,
    payload: dict,
    timeout: float = 20.0,
    max_attempts: int = 3,
) -> AdvisorResponse:
    endpoint = _normalize_completions_url(url)
    expected = [row["cluster"] for row in payload["survivors"]]
    resp, _attempts = call_advisor_with_retries(
        payload,
        expected,
        chat_fn=lambda msgs: _http_chat_completion(endpoint, api_key, model, msgs, timeout),
        max_attempts=max_attempts,
    )
    return resp


async def consult_advisor(
    survivors: list[CandidateScore],
    eliminated: list[CandidateScore],
    *,
    data_dir_gib: float = 0.0,
    timeout: float = 20.0,
    max_attempts: int = 3,
    env_file: str | None = None,
) -> AdvisorResponse | None:
    """Ask the configured LLM advisor to score & pick from `survivors`; None on fallback."""
    url, api_key, model = resolve_advisor_config(env_file=env_file)
    if not url or not survivors:
        if not url:
            logger.info(
                "No advisor URL configured (set CLUV_ADVISOR_URL or ~/.aleph_tyk.env); using deterministic ranker."
            )
        return None
    payload = build_advisor_payload(survivors, eliminated, data_dir_gib=data_dir_gib)
    try:
        return await asyncio.to_thread(
            _call_advisor_sync, url, api_key, model, payload, timeout, max_attempts
        )
    except Exception as exc:
        logger.warning("Advisor unavailable/invalid (%s); falling back to deterministic ranker.", exc)
        return None
