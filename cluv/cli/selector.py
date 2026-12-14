"""Elimination-first polite cluster selector & plug-in ClusterScorer protocol.

Design philosophy:
  1. ELIMINATE bad clusters first (offline, maint overlap, hardware/walltime
     mismatch, sleeping account, insufficient $SCRATCH quota for data_dir).
  2. DEDUPLICATE within each surviving cluster (pick ONE best account/GPU type,
     preferring healthy rrg/aip over def-, killing the 3D Cartesian fan-out).
  3. RANK survivors using fairshare (Scaled_LevelFS), usable capacity, home-
     cluster data locality, own queue load, and passive historical outcomes.
  4. VERIFY only the top K=3 survivors with a fast bounded `TZ=UTC sbatch --test-only`
     to catch hard Slurm rejections and tie-break gently (never raw argmin!).

A clean `ClusterScorer` protocol is defined here so `slurm-queue-time-pred` can
plug straight in later without changing `submit.py`.
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
import shlex
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Protocol

from cluv.cache import CachedClusterIntel, ClusterOutcome, Submission, get_cluster_outcomes
from cluv.cli.submit_utils.chunking import get_time_from_job_script_header
from cluv.cli.submit_utils.vram import get_gpu_request
from cluv.config import (
    DEFAULT_NO_HOME_ON_COMPUTE_CLUSTERS,
    DEFAULT_WHOLE_NODE_CLUSTERS,
    CluvConfig,
    SelectionConfig,
)
from cluv.remote import Remote, run
from cluv.sbatch_args import SbatchArgs, sbatch_args_from_list
from cluv.slurm import (
    AccountFairshare,
    TestOnlyResult,
    classify_account,
    gpu_base_model,
    parse_slurm_time,
    parse_test_only_output,
    valid_softmig_denominators,
)

logger = logging.getLogger(__name__)

_ACCOUNT_CLASS_BONUS = {
    "rrg": 1.2,
    "aip": 1.2,
    "rpp": 1.0,
    "ctb": 0.9,
    "def": 0.0,
    "cc-debug": -0.5,
    "other": 0.2,
}


@dataclass(frozen=True)
class JobRequestSummary:
    """Normalized resource requirements extracted from a Submission."""

    account: str | None
    account_class: str
    gpu_model: str | None  # lowercase base model, or None
    gpu_count: int
    cpus: int
    nodes: int
    mem_mb: int
    walltime_sec: float | None


@dataclass
class CandidateScore:
    """Elimination & scoring result for one candidate Submission."""

    submission: Submission
    request: JobRequestSummary
    intel: CachedClusterIntel | None = None
    fairshare: AccountFairshare | None = None
    usable_gpus: int = 0
    eligible_nodes: int = 0
    eligible_gpus: int = 0
    job_cluster_fraction: float = 0.0
    competing_jobs: int = 0
    rank_in_competing: int = 0
    rank_pct: float | None = None
    running_nodes: int = 0
    nodes_free_3h: int = 0
    gpus_free_3h: int = 0
    long_running_lock_pct: float | None = None
    own_pending: int = 0
    scratch_free_gib: float | None = None
    is_home_cluster: bool = False
    whole_node_only: bool = False
    node_fill_pct: float | None = None
    test_only: TestOnlyResult | None = None
    score: float = 0.0
    advisor_score: float | None = None
    advisor_reason: str | None = None
    eliminated_reason: str | None = None
    soft_eliminated: bool = False
    soft_reason: str | None = None
    reasons: list[str] = field(default_factory=list)

    @property
    def eligible(self) -> bool:
        return self.eliminated_reason is None


class ClusterScorer(Protocol):
    """Plug-in hook for future ML wait-time predictors (e.g. slurm-queue-time-pred)."""

    async def score_candidates(
        self,
        candidates: list[CandidateScore],
        intel_by_cluster: dict[str, CachedClusterIntel],
    ) -> list[CandidateScore]: ...


def _sbatch_args_from_script_header(job_script: Path) -> SbatchArgs:
    """Parse `#SBATCH ...` directives from the header of a job script into SbatchArgs."""
    if not job_script.exists():
        return {}
    tokens: list[str] = []
    try:
        for line in job_script.read_text().splitlines():
            s = line.strip()
            if s.startswith("#SBATCH"):
                rest = s[len("#SBATCH") :].strip()
                # Strip inline shell comments if any
                if " #" in rest:
                    rest = rest.split(" #", 1)[0].strip()
                if rest:
                    tokens.extend(shlex.split(rest))
            elif s and not s.startswith("#"):
                break
    except OSError:
        return {}
    return sbatch_args_from_list(tokens) if tokens else {}


def extract_request_summary(sub: Submission) -> JobRequestSummary:
    """Extract normalized (account, gpu_model, gpu_count, cpus, nodes, mem, walltime).

    Merges `#SBATCH` directives from `sub.job_script` underneath `sub.sbatch_args`
    so resources declared in the job script (e.g. `--gpus-per-node=h200:8`,
    `--nodes=1`, `--time=00:10:00`) are always respected.
    """
    script_args = _sbatch_args_from_script_header(sub.job_script)
    args: SbatchArgs = {**script_args, **sub.sbatch_args}
    acct_val = args.get("account") or args.get("A")
    acct = str(acct_val).strip() if acct_val else None

    gpu_req = get_gpu_request(args, sub.job_script)
    gpu_model = gpu_base_model(gpu_req.model) if (gpu_req and gpu_req.model) else None
    gpu_count = gpu_req.count if gpu_req else 0

    def _int_arg(*keys: str, default: int = 1) -> int:
        for k in keys:
            if k in args and args[k] not in (True, False, ""):
                try:
                    return max(int(float(str(args[k]))), 1)
                except ValueError:
                    pass
        return default

    cpus = _int_arg("cpus-per-task", "c", default=1)
    nodes = _int_arg("nodes", "N", default=1)
    # If requested via --gpus-per-node=<type>:N and nodes > 1, total GPUs = per_node * nodes
    if gpu_req and gpu_req.flag == "gpus-per-node" and nodes > 1:
        gpu_count = gpu_req.count * nodes

    mem_mb = 0
    mem_raw = args.get("mem")
    if mem_raw and isinstance(mem_raw, (str, int, float)):
        s = str(mem_raw).strip().upper()
        mult = 1.0
        if s.endswith("G") or s.endswith("GB"):
            mult = 1024.0
            s = s.rstrip("GB")
        elif s.endswith("T") or s.endswith("TB"):
            mult = 1024.0 * 1024.0
            s = s.rstrip("TB")
        elif s.endswith("M") or s.endswith("MB"):
            s = s.rstrip("MB")
        try:
            mem_mb = int(float(s) * mult)
        except ValueError:
            mem_mb = 0

    walltime_sec: float | None = None
    time_raw = args.get("time") or args.get("t")
    if not time_raw and sub.job_script.exists():
        time_raw = get_time_from_job_script_header(sub.job_script)
    if time_raw:
        try:
            walltime_sec = parse_slurm_time(str(time_raw)).total_seconds()
        except ValueError:
            walltime_sec = None

    return JobRequestSummary(
        account=acct,
        account_class=classify_account(acct or ""),
        gpu_model=gpu_model,
        gpu_count=gpu_count,
        cpus=cpus,
        nodes=nodes,
        mem_mb=mem_mb,
        walltime_sec=walltime_sec,
    )


def _maint_overlap_reason(
    intel: CachedClusterIntel, walltime_sec: float | None, now_utc: datetime
) -> str | None:
    """Return a reason string if an active/upcoming MAINT reservation overlaps the job window."""
    horizon_sec = walltime_sec if walltime_sec is not None else 3600.0
    job_end = now_utc + timedelta(seconds=horizon_sec)
    total_nodes = sum(p.nodes for p in intel.partition_caps) if intel.partition_caps else 0
    for r in intel.reservations:
        if not r.is_maint or r.start_utc is None:
            continue
        # Only eliminate on cluster-wide or large maint (>=25% of nodes, or unknown total)
        if total_nodes > 0 and r.nodes > 0 and r.nodes < 0.25 * total_nodes:
            continue
        r_end = r.end_utc or (r.start_utc + timedelta(hours=24))
        if r.start_utc <= job_end and r_end >= now_utc:
            starts_in_h = (r.start_utc - now_utc).total_seconds() / 3600.0
            if starts_in_h <= 0:
                return f"active maintenance ({r.name})"
            return f"maintenance '{r.name}' starts in {starts_in_h:.1f}h"
    return None


def _resolve_fairshare(
    intel: CachedClusterIntel, account: str | None, is_gpu: bool
) -> tuple[AccountFairshare | None, str | None]:
    """Match fairshare strictly respecting `_gpu` vs `_cpu` account suffixes.

    Returns `(fairshare_or_none, mismatch_error_or_none)`.
    - A GPU job MUST NOT use a `_cpu` account's fairshare (and is eliminated if
      only `<acct>_cpu` exists on that cluster).
    - A CPU job MUST NOT use a `_gpu` account's fairshare (and is eliminated if
      only `<acct>_gpu` exists on that cluster).
    """
    if not intel.fairshare:
        return None, None

    want_suffix = "_gpu" if is_gpu else "_cpu"
    wrong_suffix = "_cpu" if is_gpu else "_gpu"

    if account:
        # 1. Exact resource-typed match first (e.g. def-example_gpu for GPU jobs on split-account clusters)
        typed_key = f"{account}{want_suffix}"
        if typed_key in intel.fairshare:
            return intel.fairshare[typed_key], None
        # 2. Exact match — reject if the user explicitly passed a wrong-type suffix
        if account in intel.fairshare:
            if account.endswith(wrong_suffix):
                kind = "CPU-only" if wrong_suffix == "_cpu" else "GPU-only"
                return None, f"account '{account}' is {kind} (cannot run {'GPU' if is_gpu else 'CPU'} job)"
            return intel.fairshare[account], None
        # 3. Check if ONLY the opposite resource type exists on this cluster
        wrong_key = f"{account}{wrong_suffix}"
        if wrong_key in intel.fairshare:
            kind = "CPU-only" if wrong_suffix == "_cpu" else "GPU-only"
            return None, f"account '{account}' is {kind} on this cluster (only '{wrong_key}' found)"
        return None, None

    # No account specified: filter to accounts compatible with this job type
    compat = [
        v for k, v in intel.fairshare.items()
        if not k.endswith(wrong_suffix) and not v.sleeping
    ]
    if compat:
        return max(compat, key=lambda a: 10.0 if a.waking_def else a.scaled_levelfs), None
    if any(k.endswith(wrong_suffix) for k in intel.fairshare):
        kind = "CPU-only" if wrong_suffix == "_cpu" else "GPU-only"
        return None, f"only {kind} accounts available on this cluster"
    return next(iter(intel.fairshare.values())), None


def _compute_hardware_fit(
    intel: CachedClusterIntel, req: JobRequestSummary
) -> tuple[str | None, int, int, int, set[str]]:
    """Check hardware/walltime compatibility.

    Returns `(disqualify_reason, usable_gpus, elig_nodes, elig_gpus, competing_partitions)`.
    `competing_partitions` includes ALL overlapping partitions sharing the same
    physical GPU/CPU pool (not just the job's exact walltime tier).
    """
    caps = intel.partition_caps
    if not caps:
        usable = (
            intel.usable_gpus.get(req.gpu_model, intel.usable_gpus.get("gpu", 0))
            if req.gpu_model
            else sum(v for k, v in intel.usable_gpus.items() if k != "gpu") or intel.usable_gpus.get("gpu", 0)
        )
        return None, usable, 0, 0, set()

    # Pool-matching partitions (strict separation: CPU jobs NEVER run on GPU-only partitions!)
    pool_matching = []
    for p in caps:
        if req.gpu_count > 0:
            if p.gpus_per_node <= 0:
                continue
            if req.gpu_model and p.gpu_model and p.gpu_model != req.gpu_model:
                continue
        else:
            if p.gpus_per_node > 0:
                continue
        pool_matching.append(p)

    # Size-matching partitions (nodes big enough for one node of this request)
    matching = []
    for p in pool_matching:
        if req.gpu_count > 0:
            per_node_need = math.ceil(req.gpu_count / max(req.nodes, 1))
            if p.gpus_per_node < per_node_need:
                continue
        if p.cpus_per_node > 0 and req.cpus > p.cpus_per_node:
            continue
        if p.mem_mb_per_node > 0 and req.mem_mb > p.mem_mb_per_node:
            continue
        matching.append(p)

    if not matching:
        if req.gpu_count > 0:
            have = sorted({f"{p.gpu_model}({p.gpus_per_node}/n)" for p in caps if p.gpu_model})
            per_node_need = math.ceil(req.gpu_count / max(req.nodes, 1))
            want = f"{per_node_need}x {req.gpu_model or 'gpu'}/node"
            return f"no matching GPU hardware (want {want}, has {', '.join(have) if have else 'none'})", 0, 0, 0, set()
        if not pool_matching and any(p.gpus_per_node > 0 for p in caps):
            return "GPU-only cluster (no CPU-only partition)", 0, 0, 0, set()
        return f"node resources too small (want {req.cpus} CPU / {req.mem_mb} MB)", 0, 0, 0, set()

    if req.walltime_sec is not None:
        wt_ok = [p for p in matching if p.max_time_sec is None or p.max_time_sec >= req.walltime_sec]
        if not wt_ok:
            max_h = max((p.max_time_sec or 0.0) for p in matching) / 3600.0
            return (
                f"walltime {req.walltime_sec / 3600:.1f}h exceeds cluster max {max_h:.1f}h",
                0,
                0,
                0,
                set(),
            )
        matching = wt_ok

    elig_nodes = max(p.nodes for p in matching)
    elig_gpus = max(p.nodes * p.gpus_per_node for p in matching) if req.gpu_count > 0 else 0
    competing_parts = {p.partition for p in pool_matching}

    if req.nodes > elig_nodes:
        return f"needs {req.nodes} nodes, but only {elig_nodes} eligible on cluster", 0, elig_nodes, elig_gpus, competing_parts
    if req.gpu_count > 0 and elig_gpus > 0 and req.gpu_count > elig_gpus:
        return f"needs {req.gpu_count} GPUs, but only {elig_gpus} eligible on cluster", 0, elig_nodes, elig_gpus, competing_parts

    if req.gpu_count > 0:
        if req.gpu_model and req.gpu_model in intel.usable_gpus:
            usable = intel.usable_gpus[req.gpu_model]
        else:
            models = {p.gpu_model for p in matching if p.gpu_model}
            usable = sum(intel.usable_gpus.get(m, 0) for m in models) or intel.usable_gpus.get("gpu", 0)
    else:
        usable = 0
    return None, usable, elig_nodes, elig_gpus, competing_parts


def compute_kamil_and_running_metrics(
    intel: CachedClusterIntel,
    competing_parts: set[str],
    our_effective_levelfs: float,
) -> tuple[int, int, float | None, int, int, int, float | None]:
    """Compute Kamil's competing queue rank & running-job turnover across overlapping partitions.

    Returns `(competing_jobs, rank_in_competing, rank_pct, running_nodes,
              nodes_free_3h, gpus_free_3h, long_running_lock_pct)`.
    """
    # 1. Competing pending jobs & rank (using PII-free LevelFS buckets)
    competing_jobs = 0
    jobs_ahead = 0
    for b in intel.competing_queue:
        if competing_parts and b.partition not in competing_parts:
            continue
        competing_jobs += b.job_count
        if b.levelfs_bucket > our_effective_levelfs:
            jobs_ahead += b.job_count

    if competing_jobs > 0:
        rank = jobs_ahead + 1
        rank_pct: float | None = (rank / (competing_jobs + 1)) * 100.0
    else:
        rank = 1
        rank_pct = 0.0 if intel.competing_queue else None

    # 2. Running load, short-horizon freeing (<3h), and long-running lock (>12h)
    r_nodes = 0
    n_free_3h = 0
    g_free_3h = 0
    n_locked = 0
    for rb in intel.running_turnover:
        if competing_parts and rb.partition not in competing_parts:
            continue
        r_nodes += rb.running_nodes
        n_free_3h += rb.nodes_free_3h
        g_free_3h += rb.gpus_free_3h
        n_locked += rb.nodes_locked_gt12h

    lock_pct: float | None = (n_locked / r_nodes * 100.0) if r_nodes > 0 else None
    return competing_jobs, rank, rank_pct, r_nodes, n_free_3h, g_free_3h, lock_pct


def _cluster_policies(
    cluster: str, cluv_config: CluvConfig | None
) -> tuple[bool, bool, str | None, str | None]:
    """Return `(whole_node_only, home_on_compute, results_path_str, remote_data_path_str)`."""
    if cluv_config is not None and cluster in cluv_config.clusters:
        cc = cluv_config.get_cluster_config(cluster)
        return (
            cc.whole_node_only,
            cc.home_on_compute,
            str(cc.results_path),
            cluv_config.remote_data_path,
        )
    return (
        cluster.lower() in DEFAULT_WHOLE_NODE_CLUSTERS,
        cluster.lower() not in DEFAULT_NO_HOME_ON_COMPUTE_CLUSTERS,
        None,
        None,
    )


def _node_fill_pct(intel: CachedClusterIntel, req: JobRequestSummary) -> float | None:
    """Estimate fraction (0..100%) of a single node consumed by this request."""
    if not intel.partition_caps:
        return None
    if req.gpu_count > 0:
        gpu_caps = [p.gpus_per_node for p in intel.partition_caps if p.gpus_per_node > 0]
        if gpu_caps:
            per_node_cap = max(gpu_caps)
            req_per_node = req.gpu_count / max(req.nodes, 1)
            return min(req_per_node / per_node_cap * 100.0, 100.0)
    cpu_caps = [p.cpus_per_node for p in intel.partition_caps if p.cpus_per_node > 0]
    if cpu_caps:
        per_node_cap = max(cpu_caps)
        req_per_node = req.cpus / max(req.nodes, 1)
        return min(req_per_node / per_node_cap * 100.0, 100.0)
    return None


def evaluate_and_rank(
    cluster_to_submissions: dict[str, list[Submission]],
    intel_by_cluster: dict[str, CachedClusterIntel],
    *,
    home_cluster: str | None = None,
    data_dir_gib: float = 0.0,
    config: SelectionConfig | None = None,
    cluv_config: CluvConfig | None = None,
    outcomes_by_cluster: dict[str, list[ClusterOutcome]] | None = None,
    now_utc: datetime | None = None,
) -> tuple[list[CandidateScore], list[CandidateScore]]:
    """Stage 1 (eliminate) + within-cluster dedup + Stage 2 (rank survivors).

    Returns `(survivors_sorted, eliminated)` — one best candidate per cluster.
    """
    cfg = config or SelectionConfig()
    now = now_utc or datetime.now(tz=timezone.utc)

    per_cluster_best: list[CandidateScore] = []
    eliminated: list[CandidateScore] = []

    for cluster, subs in cluster_to_submissions.items():
        if not subs:
            continue
        intel = intel_by_cluster.get(cluster)
        is_home = (home_cluster is not None and cluster == home_cluster)
        whole_node_only, home_on_compute, res_path_s, rem_data_s = _cluster_policies(
            cluster, cluv_config
        )

        cluster_candidates: list[CandidateScore] = []
        cluster_eliminated: list[CandidateScore] = []

        for sub in subs:
            req = extract_request_summary(sub)
            cs = CandidateScore(
                submission=sub,
                request=req,
                intel=intel,
                is_home_cluster=is_home,
                whole_node_only=whole_node_only,
            )

            # Gate 0: $HOME-on-compute safety (e.g. Trillium / Killarney reject $HOME paths)
            if not home_on_compute:
                for label, p_str in (("results_path", res_path_s), ("remote_data_path", rem_data_s)):
                    if p_str and (p_str.startswith("$HOME") or p_str.startswith("/home/")):
                        cs.eliminated_reason = (
                            f"{label} uses $HOME, but {cluster} does not mount $HOME on compute nodes"
                        )
                        break
                if cs.eliminated_reason:
                    cluster_eliminated.append(cs)
                    continue

            # Gate 1: online?
            if intel is None or not intel.online:
                cs.eliminated_reason = "offline / unreachable"
                cluster_eliminated.append(cs)
                continue

            # Gate 2: maintenance reservation overlap
            maint = _maint_overlap_reason(intel, req.walltime_sec, now)
            if maint:
                cs.eliminated_reason = maint
                cluster_eliminated.append(cs)
                continue

            # Gate 3: hardware, walltime & cluster capacity fit
            hw_err, usable_gpus, elig_nodes, elig_gpus, comp_parts = _compute_hardware_fit(intel, req)
            cs.usable_gpus = usable_gpus
            cs.eligible_nodes = elig_nodes
            cs.eligible_gpus = elig_gpus
            if hw_err:
                cs.eliminated_reason = hw_err
                cluster_eliminated.append(cs)
                continue

            # Gate 4: fairshare (strict _gpu vs _cpu matching; waking def-* is HIGH priority!)
            fs, fs_err = _resolve_fairshare(intel, req.account, is_gpu=(req.gpu_count > 0))
            cs.fairshare = fs
            if fs_err:
                cs.eliminated_reason = fs_err
                cluster_eliminated.append(cs)
                continue
            if fs is not None and fs.sleeping and not fs.waking_def:
                cs.eliminated_reason = f"account '{fs.account}' has no allocation (RawShares={fs.raw_shares})"
                cluster_eliminated.append(cs)
                continue

            # Gate 5: $SCRATCH quota headroom for remote data staging
            if intel.storage.scratch_quota > 0:
                free_gib = max(intel.storage.scratch_quota - intel.storage.scratch_used, 0.0)
                cs.scratch_free_gib = free_gib
                if not is_home:
                    needed = cfg.scratch_safety_multiplier * data_dir_gib + cfg.scratch_safety_gib
                    if free_gib < needed:
                        cs.eliminated_reason = (
                            f"$SCRATCH low ({free_gib:.1f} GiB free < {needed:.1f} GiB needed)"
                        )
                        cluster_eliminated.append(cs)
                        continue

            # Cluster-size impact: don't swamp a tiny 10-node cluster with a 2-node job!
            frac_nodes = (req.nodes / elig_nodes) if elig_nodes > 0 else 0.0
            frac_gpus = (req.gpu_count / elig_gpus) if (req.gpu_count > 0 and elig_gpus > 0) else 0.0
            job_frac = max(frac_nodes, frac_gpus)
            cs.job_cluster_fraction = job_frac
            if elig_nodes > 0 and job_frac > cfg.max_cluster_fraction_soft:
                cs.soft_eliminated = True
                cs.soft_reason = (
                    f"job takes {job_frac * 100:.0f}% of small {elig_nodes}-node cluster"
                )
                cs.reasons.append(cs.soft_reason)

            # Whole-node cluster utilization check (e.g. Trillium CPU requires full 192-core nodes!)
            fill = _node_fill_pct(intel, req)
            cs.node_fill_pct = fill
            if whole_node_only and fill is not None and fill < 50.0:
                cs.soft_eliminated = True
                if not cs.soft_reason:
                    cs.soft_reason = f"whole-node cluster (job uses only {fill:.0f}% of a node)"
                cs.reasons.append(f"whole-node ({fill:.0f}% fill)")

            # Effective LevelFS: for waking def-*, intel.py has already substituted the
            # cluster's active default share into `scaled_levelfs` (fall back to 10.0 only
            # when no active def-* share was observable on the cluster).
            if fs is None:
                eff_lfs = 1.0
            elif fs.waking_def:
                eff_lfs = fs.scaled_levelfs if fs.raw_shares > 1 else max(fs.scaled_levelfs, 10.0)
                pct_s = f"{fs.percent_use:.0f}% used" if fs.percent_use is not None else "0% used"
                cs.reasons.append(f"waking def (est LevelFS={eff_lfs:.1f}, {pct_s})")
            else:
                eff_lfs = fs.scaled_levelfs
                if eff_lfs < cfg.min_levelfs_soft_floor:
                    cs.soft_eliminated = True
                    if not cs.soft_reason:
                        cs.soft_reason = (
                            f"low fairshare (LevelFS={eff_lfs:.3f} < {cfg.min_levelfs_soft_floor})"
                        )
                    cs.reasons.append(f"very low LevelFS ({eff_lfs:.3f})")

            # Kamil's 4 metrics + running turnover across overlapping partitions
            (
                comp_jobs,
                rank_in_comp,
                rank_pct,
                r_nodes,
                n_free_3h,
                g_free_3h,
                lock_pct,
            ) = compute_kamil_and_running_metrics(intel, comp_parts, eff_lfs)
            cs.competing_jobs = comp_jobs
            cs.rank_in_competing = rank_in_comp
            cs.rank_pct = rank_pct
            cs.running_nodes = r_nodes
            cs.nodes_free_3h = n_free_3h
            cs.gpus_free_3h = g_free_3h
            cs.long_running_lock_pct = lock_pct

            # --- Stage 2: transparent additive score ---
            score = 0.0
            if fs is not None:
                lfs_clamped = min(max(eff_lfs, 0.01), 100.0)
                score += 2.0 * math.log10(lfs_clamped) + _ACCOUNT_CLASS_BONUS.get(fs.account_class, 0.0)
                if not fs.waking_def:
                    cs.reasons.append(f"LevelFS={fs.scaled_levelfs:.2f} ({fs.account_class})")

            # Kamil queue rank signal (higher priority among competing jobs + more nodes per job ahead)
            if rank_pct is not None and comp_jobs > 0:
                score += 1.5 * (1.0 - rank_pct / 100.0)
                if elig_nodes > 0:
                    score += 0.6 * math.log1p(elig_nodes / max(rank_in_comp, 1))
                cs.reasons.append(f"rank {rank_in_comp}/{comp_jobs} ({rank_pct:.0f}%)")

            # Cluster size & low-impact preference
            if elig_nodes > 0:
                score += 0.6 * math.log1p(elig_nodes) - 3.0 * job_frac

            # Running-job turnover (capacity freeing soon vs locked under >12h jobs)
            free_3h = g_free_3h if req.gpu_count > 0 else n_free_3h
            if free_3h > 0:
                score += 0.6 * math.log1p(free_3h)
            if lock_pct is not None:
                score -= 0.8 * (lock_pct / 100.0)

            if req.gpu_count > 0:
                score += 1.0 * math.log1p(usable_gpus)
                if usable_gpus >= req.gpu_count:
                    score += 0.6
                    cs.reasons.append(f"{usable_gpus} usable GPUs")
                elif usable_gpus == 0:
                    score -= 0.4

            own_pd = intel.own_job_states.get("PENDING", 0)
            cs.own_pending = own_pd
            if own_pd > 0:
                score -= 0.4 * math.log1p(own_pd)
                cs.reasons.append(f"{own_pd} own PD")

            if is_home:
                loc_bonus = 0.4 + 0.5 * math.log1p(max(data_dir_gib, 0.0))
                score += loc_bonus
                cs.reasons.append("home cluster")

            outs = (
                outcomes_by_cluster.get(cluster)
                if outcomes_by_cluster is not None
                else get_cluster_outcomes(cluster)
            )
            if outs and len(outs) >= 3:
                med_wait_h = sorted(o.wait_sec for o in outs)[len(outs) // 2] / 3600.0
                score -= 0.3 * math.log1p(med_wait_h)
                cs.reasons.append(f"past med {med_wait_h:.1f}h")

            cs.score = round(score, 3)
            cluster_candidates.append(cs)

        # Within-cluster dedup: pick ONE best (account, gpu_type) per cluster
        if cluster_candidates:
            cluster_candidates.sort(key=lambda c: (not c.soft_eliminated, c.score), reverse=True)
            per_cluster_best.append(cluster_candidates[0])
        elif cluster_eliminated:
            eliminated.append(cluster_eliminated[0])

    # Apply soft elimination only if at least one non-soft-eliminated cluster survived
    strong = [c for c in per_cluster_best if not c.soft_eliminated]
    if strong:
        for c in per_cluster_best:
            if c.soft_eliminated:
                c.eliminated_reason = c.soft_reason or "soft-eliminated"
                eliminated.append(c)
        survivors = sorted(strong, key=lambda c: c.score, reverse=True)
    else:
        survivors = sorted(per_cluster_best, key=lambda c: c.score, reverse=True)

    return survivors, eliminated


async def probe_top_k_test_only(
    survivors: list[CandidateScore],
    *,
    top_k: int = 3,
    timeout: float = 15.0,
) -> tuple[list[CandidateScore], list[CandidateScore]]:
    """Stage 3: run `TZ=UTC sbatch --test-only` on ONLY the top K survivors.

    Primary role: eliminate clusters that return hard Slurm rejections.
    Secondary role: gentle clamped tie-breaker (max +/- 0.8 score adjustment,
    never raw argmin so simulator hallucinations cannot hijack placement).
    """
    to_probe = survivors[:top_k]
    rest = survivors[top_k:]

    async def _probe_one(cs: CandidateScore) -> TestOnlyResult | None:
        sub = cs.submission
        # Convert `sbatch --parsable` -> `TZ=UTC sbatch --test-only`
        cmd = sub.sbatch_command.replace("sbatch --parsable", "TZ=UTC sbatch --test-only", 1)
        try:
            if sub.remote is not None:
                res = await asyncio.wait_for(
                    sub.remote.run(cmd, hide=True, warn=True, display=False),
                    timeout=timeout,
                )
            else:
                res = await asyncio.wait_for(
                    run(tuple(shlex.split(cmd)), hide=True, warn=True),
                    timeout=timeout,
                )
            combined = (res.stdout or "") + "\n" + (res.stderr or "")
            return parse_test_only_output(combined, res.returncode)
        except asyncio.TimeoutError:
            logger.info("--test-only timed out on %s after %.0fs", sub.cluster, timeout)
            return None
        except Exception as exc:
            logger.debug("--test-only error on %s: %s", sub.cluster, exc)
            return None

    results = await asyncio.gather(*(_probe_one(c) for c in to_probe))
    kept: list[CandidateScore] = []
    rejected: list[CandidateScore] = []
    for cs, res in zip(to_probe, results):
        cs.test_only = res
        if res is None:
            cs.reasons.append("test-only timeout")
            kept.append(cs)
            continue
        if not res.ok:
            err = res.error or "rejected by sbatch --test-only"
            # If the script simply hasn't been synced to that remote yet, don't eliminate!
            if "unable to open file" in err.lower() or "no such file" in err.lower():
                cs.reasons.append("script not yet synced (skip test-only)")
                kept.append(cs)
            else:
                cs.eliminated_reason = f"sbatch rejected: {err}"
                rejected.append(cs)
            continue
        if res.est_wait_sec is not None:
            # Validation only — per Alliance scheduling consensus, --test-only is
            # too noisy on massive GP clusters to alter cluster scores!
            est_h = res.est_wait_sec / 3600.0
            cs.reasons.append(f"test-only ok (~{est_h:.1f}h, unranked)")
        kept.append(cs)

    final_survivors = sorted(kept + rest, key=lambda c: c.score, reverse=True)
    return final_survivors, rejected


# ---------------------------------------------------------------------------
# Alliance-Slurm preflight validator & typed GPU flag resolver
# ---------------------------------------------------------------------------

_SOFTMIG_REQ_RE = re.compile(r"gpu:([a-z0-9_]+)\.(\d+):(\d+)", re.IGNORECASE)


def preflight_check_submission(
    sub: Submission, intel: CachedClusterIntel | None = None
) -> list[str]:
    """Check a submission against Alliance Slurm rules; returns human-readable warnings.

    Checks:
      1. Job script starts with `#!/bin/bash` (required by Alliance Lua submit plugins).
      2. No explicit `--partition` / `-p` (Alliance Lua auto-routes by `--time` and resources).
      3. `--time` and `--mem` explicitly set (defaults are 60 min / very low cgroup mem).
      4. Soft-MIG dot-notation (`gpu:<type>.<denom>:1`) validity against `shard:` inventory.
    """
    warnings: list[str] = []
    args = sub.sbatch_args

    # 1. Shebang & #SBATCH header scan
    script_text = ""
    if sub.job_script.exists():
        try:
            script_text = sub.job_script.read_text()
            first_line = script_text.splitlines()[0].strip() if script_text.splitlines() else ""
            if not first_line.startswith("#!/bin/bash"):
                warnings.append(
                    f"Job script {sub.job_script} does not start with `#!/bin/bash` "
                    "(some Alliance submit plugins reject scripts without it)."
                )
        except OSError:
            pass

    header_lines = [
        ln for ln in script_text.splitlines() if ln.strip().startswith("#SBATCH")
    ]
    header_joined = "\n".join(header_lines)

    # 2. Explicit --partition / -p warning
    if any(k in args for k in ("partition", "p")) or re.search(
        r"#SBATCH\s+(?:--partition\b|-p\b)", header_joined
    ):
        warnings.append(
            "Explicit `--partition`/`-p` detected — Alliance clusters auto-route partitions "
            "via Lua from `--time` and resources; omit `--partition` to avoid mismatches."
        )

    # 3. Missing --time / --mem warnings
    has_time = any(k in args for k in ("time", "t")) or bool(
        re.search(r"#SBATCH\s+(?:--time\b|-t\b)", header_joined)
    )
    if not has_time:
        warnings.append(
            "No `--time` set — Alliance clusters default to 60 min and use `--time` to route partitions."
        )

    has_mem = any(k in args for k in ("mem", "mem-per-cpu", "mem-per-gpu")) or bool(
        re.search(r"#SBATCH\s+--mem(?:|-per-cpu|-per-gpu)\b", header_joined)
    )
    if not has_mem:
        warnings.append(
            "No `--mem` set — Alliance clusters enforce a very low cgroup memory default."
        )

    # 4. Soft-MIG dot-notation check (`--gres=gpu:<type>.<denom>:1`)
    gres_val = str(args.get("gres", ""))
    m_sm = _SOFTMIG_REQ_RE.search(gres_val)
    if m_sm:
        denom = int(m_sm.group(2))
        count = int(m_sm.group(3))
        if denom == 1:
            warnings.append(
                f"Soft-MIG denominator `.1` in `{gres_val}` is rejected on Alliance clusters — "
                "request a whole GPU normally (`--gpus-per-node=<type>:1`)."
            )
        if count != 1:
            warnings.append(
                f"Soft-MIG count must be 1 (`{gres_val}` requested {count})."
            )
        if intel is not None and intel.partition_caps:
            valid_denoms: set[int] = set()
            for cap in intel.partition_caps:
                valid_denoms.update(valid_softmig_denominators(cap.gpus_per_node, cap.shards_per_node))
            if not valid_denoms:
                warnings.append(
                    f"Cluster {sub.cluster} advertises no `shard:` GRES; Soft-MIG `{gres_val}` may be rejected."
                )
            elif denom not in valid_denoms:
                warnings.append(
                    f"Soft-MIG denominator `.{denom}` not in {sub.cluster}'s valid set {sorted(valid_denoms)}."
                )

    return warnings


def resolve_bare_gpu_flag(
    sbatch_args: SbatchArgs, intel: CachedClusterIntel | None
) -> SbatchArgs:
    """Upgrade bare GPU counts (`gpus=1`, `gpus-per-node=1`, `gres=gpu:1`) to typed `--gpus-per-node=<type>:N`.

    Alliance docs prefer `--gpus-per-node=<type>:N` and several clusters reject bare
    `gpu:N`. Already-typed GPU or MIG/Soft-MIG requests are left untouched.
    """
    if intel is None:
        return dict(sbatch_args)

    # Discover primary GPU model on the winning cluster
    models: list[str] = []
    for cap in intel.partition_caps:
        if cap.gpu_model and cap.gpu_model not in models:
            models.append(cap.gpu_model)
    if not models:
        models = [k for k in intel.total_gpus if k != "gpu"]
    if len(models) != 1:
        # Ambiguous multi-model cluster or CPU-only -> do not guess!
        return dict(sbatch_args)
    gpu_type = models[0]

    out = dict(sbatch_args)
    for key in ("gpus-per-node", "gpus", "G"):
        val = out.get(key)
        if val is not None and re.fullmatch(r"\d+", str(val).strip()):
            count = str(val).strip()
            out.pop(key)
            out["gpus-per-node"] = f"{gpu_type}:{count}"
            return out

    gres_val = out.get("gres")
    if gres_val is not None and isinstance(gres_val, str):
        m = re.fullmatch(r"gpu:(\d+)", gres_val.strip(), re.IGNORECASE)
        if m:
            out.pop("gres")
            out["gpus-per-node"] = f"{gpu_type}:{m.group(1)}"
            return out

    return out
