"""Unit tests for dirty-cluv: parsers, elimination-first selector, single-submit, advisor, ledger."""

from __future__ import annotations

import datetime
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from cluv.cache import (
    CachedClusterIntel,
    ClusterOutcome,
    RemoteStagingRecord,
    Submission,
    add_staging_record,
    get_cluster_outcomes,
    get_staging_records,
    record_cluster_outcome,
    update_staging_record_state,
)
from cluv.cli.advisor import (
    AdvisorResponse,
    _extract_json_object,
    _normalize_completions_url,
    build_advisor_payload,
    call_advisor_with_retries,
    consult_advisor,
    parse_env_file,
    resolve_advisor_config,
    validate_advisor_response,
)
from cluv.cli.intel import parse_intel_bundle
from cluv.cli.selector import (
    evaluate_and_rank,
    preflight_check_submission,
    resolve_bare_gpu_flag,
)
from cluv.cli.staging import _is_remote_path_still_needed, format_disconnected_ledger_reminders
from cluv.config import CluvConfig, PartialClusterConfig, SelectionConfig
from cluv.slurm import (
    AccountFairshare,
    CompetingQueueBucket,
    PartitionCap,
    ReservationInfo,
    RunningPoolBucket,
    StorageStats,
    parse_competing_queue,
    parse_partition_topology,
    parse_reservations,
    parse_running_turnover,
    parse_sshare2,
    parse_sshare_fallback,
    parse_test_only_output,
    parse_usable_gpus,
    valid_softmig_denominators,
)

# ---------------------------------------------------------------------------
# Pure Slurm parser tests
# ---------------------------------------------------------------------------


def test_parse_sshare2():
    raw = """\
Account               RawShares  RecentUsage   PercentUse   Scaled_LevelFS
-------------------- ---------- ------------ ------------ ----------------
aip-example              118120        39766       33.67%         2.970381
cc-debug                      1            7           NA         0.139814
def-example              107002            4        0.00%     30101.712334

= Scaled LevelFS =
- EN: A value of 1.0 represents a usage equivalent to the target.
"""
    res = parse_sshare2(raw)
    assert set(res) == {"aip-example", "cc-debug", "def-example"}
    assert res["aip-example"].account_class == "aip"
    assert res["aip-example"].sleeping is False
    assert abs(res["aip-example"].scaled_levelfs - 2.970381) < 1e-5
    assert abs((res["aip-example"].percent_use or 0) - 33.67) < 1e-2
    assert res["cc-debug"].sleeping is True
    assert res["cc-debug"].percent_use is None
    assert res["def-example"].scaled_levelfs == 1e4  # capped at 1e4


def test_parse_sshare_fallback_ignores_users_and_root():
    raw = """\
root||0|0.000000|9465778141225||
 aip-alpha||118120|0.013811|5765957590|0.000609|22.672433
 aip-alpha|someone|1|0.000000|100|0.000001|
 def-beta||1|0.000001|0|0.000000|inf
"""
    res = parse_sshare_fallback(raw)
    assert set(res) == {"aip-alpha", "def-beta"}
    assert abs(res["aip-alpha"].scaled_levelfs - 22.672433) < 1e-4
    # def-* with RawShares=1 is waking_def (0% recent usage -> high priority!), NOT dead/sleeping
    assert res["def-beta"].waking_def is True
    assert res["def-beta"].sleeping is False
    assert res["def-beta"].scaled_levelfs == 1e4


def test_parse_usable_gpus_motd_and_scontrol():
    assert parse_usable_gpus("gpu_total=976\ngpu_usable=95\n") == {"gpu": 95}

    # Node 1: 4 GPUs, 2 alloc, 64 CPUs, 32 alloc, 512000 MB, 256000 alloc -> 2 usable l40s
    # Node 2: 4 GPUs, 2 alloc, 64 CPUs, 60 alloc (only 4 free CPUs < 16/gpu!) -> 0 usable l40s
    # Node 3: DRAIN -> 0 usable
    scontrol_out = (
        "NodeName=n1 State=MIXED RealMemory=512000 AllocMem=256000 "
        "CfgTRES=cpu=64,mem=512000M,gres/gpu=4,gres/gpu:l40s=4 "
        "AllocTRES=cpu=32,mem=256000M,gres/gpu=2\n"
        "NodeName=n2 State=MIXED RealMemory=512000 AllocMem=100000 "
        "CfgTRES=cpu=64,mem=512000M,gres/gpu=4,gres/gpu:l40s=4 "
        "AllocTRES=cpu=60,mem=100000M,gres/gpu=2\n"
        "NodeName=n3 State=DRAIN RealMemory=512000 AllocMem=0 "
        "CfgTRES=cpu=64,mem=512000M,gres/gpu=4,gres/gpu:l40s=4 AllocTRES=\n"
    )
    assert parse_usable_gpus(scontrol_out) == {"l40s": 2}


def test_parse_partition_topology_and_reservations():
    sinfo_out = (
        "gpubase_bygpu_b1*|3:00:00|230|gpu:l40s:4(S:0-1)|64|515000\n"
        "gpubase_bygpu_b5|7-00:00:00|30|gpu:l40s:4(S:0-1)|64|515000\n"
    )
    caps = parse_partition_topology(sinfo_out)
    assert len(caps) == 2
    assert caps[0].partition == "gpubase_bygpu_b1"
    assert caps[0].gpu_model == "l40s"
    assert caps[0].gpus_per_node == 4
    assert caps[0].max_time_sec == 3 * 3600
    assert caps[1].max_time_sec == 7 * 86400

    resv = parse_reservations("maint_dec|2026-12-12T08:00:00|2026-12-12T16:00:00|ACTIVE|200|n[1-200]\n")
    assert len(resv) == 1
    assert resv[0].is_maint is True
    assert resv[0].nodes == 200


def test_parse_test_only_output_handles_stray_token_and_errors():
    now = datetime.datetime(2026, 12, 11, 12, 0, 0, tzinfo=datetime.timezone.utc)
    ok_out = (
        "sbatch: WARNING: The partition you requested (b1) is being changed to gpubase_bygpu_b3.\n"
        "sbatch: Job 2925886 to start at 2026-12-11T15:00:00 a using 8 processors on nodes n1 in partition gpubase_bygpu_b3\n"
    )
    res = parse_test_only_output(ok_out, returncode=0, now_utc=now)
    assert res.ok is True
    assert res.est_wait_sec == 3 * 3600.0
    assert res.routed_partition == "gpubase_bygpu_b3"

    err_res = parse_test_only_output("sbatch: error: Invalid account or account/partition combination", returncode=1, now_utc=now)
    assert err_res.ok is False
    assert "Invalid account" in (err_res.error or "")


# ---------------------------------------------------------------------------
# Elimination-first selector & home-cluster locality tests
# ---------------------------------------------------------------------------


def _make_sub(cluster: str, sbatch_args: dict, job_script: Path) -> Submission:
    return Submission(
        cluster=cluster,
        remote=None,
        job_script=job_script,
        sbatch_args=sbatch_args,
        program_args=[],
        sbatch_command=f"bash --login -c 'sbatch --parsable scripts/job.sh'",
        n_chunks=None,
        git_commit="abc1234",
    )


def _make_intel(
    *,
    online: bool = True,
    levelfs: float = 2.0,
    acct: str = "rrg-alpha",
    sleeping: bool = False,
    gpu_model: str = "l40s",
    gpus_per_node: int = 4,
    usable_gpus: int = 10,
    max_time_sec: float = 7 * 86400.0,
    scratch_free: float = 500.0,
    maint_start: datetime.datetime | None = None,
) -> CachedClusterIntel:
    now = datetime.datetime(2026, 12, 11, 12, 0, 0, tzinfo=datetime.timezone.utc)
    resv = []
    if maint_start is not None:
        resv.append(
            ReservationInfo(
                name="maint_window",
                start_utc=maint_start,
                end_utc=maint_start + datetime.timedelta(hours=8),
                state="INACTIVE",
                nodes=200,
                is_maint=True,
            )
        )
    return CachedClusterIntel(
        fetched_at=now,
        online=online,
        fairshare={
            acct: AccountFairshare(
                account=acct,
                raw_shares=1 if sleeping else 10000,
                percent_use=None if sleeping else 40.0,
                scaled_levelfs=levelfs,
                account_class=acct.split("-")[0],
                sleeping=sleeping,
            )
        },
        usable_gpus={gpu_model: usable_gpus},
        total_gpus={gpu_model: 100},
        storage=StorageStats(10.0, 50.0, 1000.0 - scratch_free, 1000.0),
        own_job_states={"PENDING": 0, "RUNNING": 1},
        partition_caps=[
            PartitionCap("gpu_b3", max_time_sec, 150, gpu_model, gpus_per_node, 64, 512000)
        ],
        reservations=resv,
    )


def test_elimination_gates_and_ranking(tmp_path: Path):
    script = tmp_path / "job.sh"
    script.write_text("#!/bin/bash\n#SBATCH --time=24:00:00\necho hi\n")
    now = datetime.datetime(2026, 12, 11, 12, 0, 0, tzinfo=datetime.timezone.utc)
    base_args = {"gres": "gpu:l40s:4", "cpus-per-task": 8, "mem": "64G", "time": "24:00:00"}

    subs = {
        "offline_c": [_make_sub("offline_c", base_args, script)],
        "maint_c": [_make_sub("maint_c", base_args, script)],
        "wrong_gpu": [_make_sub("wrong_gpu", base_args, script)],
        "short_wt": [_make_sub("short_wt", base_args, script)],
        "sleep_acct": [_make_sub("sleep_acct", {**base_args, "account": "rrg-noalloc"}, script)],
        "low_quota": [_make_sub("low_quota", base_args, script)],
        "hammered_def": [_make_sub("hammered_def", {**base_args, "account": "def-busy"}, script)],
        "healthy_rrg": [_make_sub("healthy_rrg", {**base_args, "account": "rrg-good"}, script)],
    }
    intel = {
        "offline_c": _make_intel(online=False),
        "maint_c": _make_intel(maint_start=now + datetime.timedelta(hours=6)),
        "wrong_gpu": _make_intel(gpu_model="v100"),
        "short_wt": _make_intel(max_time_sec=12 * 3600),
        "sleep_acct": _make_intel(acct="rrg-noalloc", sleeping=True),
        "low_quota": _make_intel(scratch_free=10.0),  # need 2*50 + 5 = 105 GiB!
        "hammered_def": _make_intel(acct="def-busy", levelfs=0.2, usable_gpus=2),
        "healthy_rrg": _make_intel(acct="rrg-good", levelfs=3.5, usable_gpus=12),
    }

    survivors, eliminated = evaluate_and_rank(
        subs,
        intel,
        home_cluster="healthy_rrg",
        data_dir_gib=50.0,
        config=SelectionConfig(),
        outcomes_by_cluster={},
        now_utc=now,
    )
    elim_names = {c.submission.cluster: c.eliminated_reason for c in eliminated}
    assert "offline_c" in elim_names
    assert "maint_c" in elim_names and "maintenance" in (elim_names["maint_c"] or "")
    assert "wrong_gpu" in elim_names and "GPU hardware" in (elim_names["wrong_gpu"] or "")
    assert "short_wt" in elim_names and "walltime" in (elim_names["short_wt"] or "")
    assert "sleep_acct" in elim_names and "no allocation" in (elim_names["sleep_acct"] or "")
    assert "low_quota" in elim_names and "$SCRATCH" in (elim_names["low_quota"] or "")

    assert [s.submission.cluster for s in survivors] == ["healthy_rrg", "hammered_def"]
    assert survivors[0].score > survivors[1].score


def test_within_cluster_dedup_picks_rrg_over_def(tmp_path: Path):
    script = tmp_path / "job.sh"
    script.write_text("#!/bin/bash\necho hi\n")
    subs = {
        "c1": [
            _make_sub("c1", {"account": "def-pi", "time": "2:00:00"}, script),
            _make_sub("c1", {"account": "rrg-pi", "time": "2:00:00"}, script),
        ]
    }
    now = datetime.datetime(2026, 12, 11, 12, 0, 0, tzinfo=datetime.timezone.utc)
    intel = {
        "c1": CachedClusterIntel(
            fetched_at=now,
            online=True,
            fairshare={
                "def-pi": AccountFairshare("def-pi", 5000, 120.0, 0.5, "def", False),
                "rrg-pi": AccountFairshare("rrg-pi", 50000, 30.0, 3.0, "rrg", False),
            },
            partition_caps=[PartitionCap("cpu_b1", 3 * 3600, 10, None, 0, 64, 128000)],
        )
    }
    survivors, _ = evaluate_and_rank(subs, intel, outcomes_by_cluster={}, now_utc=now)
    assert len(survivors) == 1
    assert survivors[0].request.account == "rrg-pi"


def test_advisor_fallback_on_unset_env_or_bad_response(tmp_path: Path, monkeypatch):
    script = tmp_path / "job.sh"
    script.write_text("#!/bin/bash\necho hi\n")
    subs = {"c1": [_make_sub("c1", {"time": "1:00:00", "gpus-per-node": "l40s:1"}, script)]}
    intel = {"c1": _make_intel()}
    survivors, eliminated = evaluate_and_rank(subs, intel, outcomes_by_cluster={})

    payload = build_advisor_payload(survivors, eliminated, data_dir_gib=12.5)
    assert payload["job_request"]["data_dir_gib"] == 12.5
    assert payload["survivors"][0]["cluster"] == "c1"

    monkeypatch.delenv("CLUV_ADVISOR_URL", raising=False)
    monkeypatch.delenv("ALEPH_API_URL", raising=False)
    monkeypatch.delenv("CLUV_ADVISOR_API_KEY", raising=False)
    monkeypatch.delenv("TYK_KEY", raising=False)
    import asyncio

    # Point at nonexistent env file so local ~/.aleph_tyk.env doesn't trigger live network
    assert asyncio.run(consult_advisor(survivors, eliminated, env_file=str(tmp_path / "missing.env"))) is None

    # Verify parsing a PAM-style ~/.aleph_tyk.env file (comments + KEY=VALUE)
    fake_env = tmp_path / "aleph_tyk.env"
    fake_env.write_text(
        "# Managed env file — do not edit\n"
        "TYK_KEY=fake-token-123\n"
        "ALEPH_API_URL=https://inference.example.org\n"
    )
    parsed = parse_env_file(str(fake_env))
    assert parsed["TYK_KEY"] == "fake-token-123"
    assert parsed["ALEPH_API_URL"] == "https://inference.example.org"

    url, key, model = resolve_advisor_config(env_file=str(fake_env))
    assert url == "https://inference.example.org"
    assert key == "fake-token-123"
    assert model == "gemma-4-26b-a4b"
    # Origin-pinning: overriding CLUV_ADVISOR_URL to a different host MUST NOT attach TYK_KEY!
    monkeypatch.setenv("CLUV_ADVISOR_URL", "https://other-host.example.net")
    url2, key2, _ = resolve_advisor_config(env_file=str(fake_env))
    assert url2 == "https://other-host.example.net"
    assert key2 == ""
    monkeypatch.delenv("CLUV_ADVISOR_URL", raising=False)
    assert _normalize_completions_url(url) == "https://inference.example.org/v1/chat/completions"
    assert _normalize_completions_url(f"{url}/v1") == "https://inference.example.org/v1/chat/completions"
    assert _extract_json_object('```json\n{"chosen_index": 0, "reason": "ok"}\n```')["chosen_index"] == 0


def test_staging_ledger_shared_fs_refcount(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("cluv.cache._get_cache_dir", lambda: tmp_path)
    now = datetime.datetime.now(tz=datetime.timezone.utc)
    add_staging_record(
        RemoteStagingRecord(
            cluster="trillium",
            job_id=101,
            remote_data_path="/scratch/u/cluv-data/proj",
            remote_results_path="/scratch/u/logs",
            staged_bytes=1024,
            submitted_at=now,
            state="active",
        )
    )
    # trillium-gpu shares NFS with trillium -> must NOT reap while trillium job 101 is active!
    assert _is_remote_path_still_needed("trillium-gpu", "/scratch/u/cluv-data/proj") is True
    # Disconnected reminder fires when trillium is not in connected set
    reminders = format_disconnected_ledger_reminders(connected_clusters={"vulcan"})
    assert len(reminders) == 1 and "trillium" in reminders[0]
    assert format_disconnected_ledger_reminders(connected_clusters={"vulcan", "trillium"}) == []
    update_staging_record_state("trillium", 101, "fetched")
    assert _is_remote_path_still_needed("trillium-gpu", "/scratch/u/cluv-data/proj") is False
    assert len(get_staging_records(state="fetched")) == 1


# ---------------------------------------------------------------------------
# Whole-node (Trillium) & $HOME-on-compute safety tests
# ---------------------------------------------------------------------------


def test_whole_node_cluster_soft_eliminated_for_fractional_job_kept_for_full_node(tmp_path: Path):
    script = tmp_path / "job.sh"
    script.write_text("#!/bin/bash\n#SBATCH --time=4:00:00\necho hi\n")
    now = datetime.datetime(2026, 12, 11, 12, 0, 0, tzinfo=datetime.timezone.utc)

    # Trillium CPU (whole_node_only=True, 192 CPUs/node): 4-CPU job (2% fill) soft-eliminated when Vulcan survives
    subs_cpu = {
        "vulcan": [_make_sub("vulcan", {"cpus-per-task": 4, "time": "4:00:00"}, script)],
        "trillium": [_make_sub("trillium", {"cpus-per-task": 4, "time": "4:00:00"}, script)],
    }
    intel_cpu = {
        "vulcan": CachedClusterIntel(
            fetched_at=now,
            online=True,
            fairshare={"aip-a": AccountFairshare("aip-a", 10000, 40.0, 2.0, "aip")},
            partition_caps=[PartitionCap("cpu_b2", 12 * 3600, 50, None, 0, 64, 256000)],
        ),
        "trillium": CachedClusterIntel(
            fetched_at=now,
            online=True,
            fairshare={"rrg-a": AccountFairshare("rrg-a", 10000, 20.0, 4.0, "rrg")},
            partition_caps=[PartitionCap("compute", 24 * 3600, 200, None, 0, 192, 768000)],
        ),
    }
    surv, elim = evaluate_and_rank(subs_cpu, intel_cpu, outcomes_by_cluster={}, now_utc=now)
    assert [s.submission.cluster for s in surv] == ["vulcan"]
    assert any(
        e.submission.cluster == "trillium" and "whole-node" in (e.eliminated_reason or "")
        for e in elim
    )

    # Trillium-GPU (verified fractional by 1/4 node = 1 GPU!): 1-GPU job is NOT soft-eliminated!
    subs_1g = {
        "vulcan": [_make_sub("vulcan", {"gres": "gpu:l40s:1", "time": "4:00:00"}, script)],
        "trillium-gpu": [_make_sub("trillium-gpu", {"gres": "gpu:l40s:1", "time": "4:00:00"}, script)],
    }
    intel_gpu = {
        "vulcan": _make_intel(gpu_model="l40s", gpus_per_node=4, usable_gpus=8, levelfs=2.0),
        "trillium-gpu": _make_intel(gpu_model="l40s", gpus_per_node=4, usable_gpus=16, levelfs=4.0),
    }
    surv_g, elim_g = evaluate_and_rank(subs_1g, intel_gpu, outcomes_by_cluster={}, now_utc=now)
    assert len(elim_g) == 0
    assert {s.submission.cluster for s in surv_g} == {"vulcan", "trillium-gpu"}


def test_no_home_on_compute_rejects_home_results_path(tmp_path: Path):
    script = tmp_path / "job.sh"
    script.write_text("#!/bin/bash\n#SBATCH --time=1:00:00\necho hi\n")
    cfg = CluvConfig(
        results_path="$HOME/bad_results",
        clusters={
            "trillium": PartialClusterConfig(),  # defaults home_on_compute=False
            "vulcan": PartialClusterConfig(),
        },
    )
    subs = {
        "trillium": [_make_sub("trillium", {"time": "1:00:00", "gpus-per-node": "l40s:1"}, script)],
        "vulcan": [_make_sub("vulcan", {"time": "1:00:00", "gpus-per-node": "l40s:1"}, script)],
    }
    intel = {"trillium": _make_intel(), "vulcan": _make_intel()}
    surv, elim = evaluate_and_rank(subs, intel, cluv_config=cfg, outcomes_by_cluster={})
    assert [s.submission.cluster for s in surv] == ["vulcan"]
    assert any(e.submission.cluster == "trillium" and "$HOME" in (e.eliminated_reason or "") for e in elim)


def test_gpu_script_directives_strict_cpu_gpu_accounts_and_gpu_only_cluster_rejection(tmp_path: Path):
    from cluv.cli.selector import extract_request_summary

    # 1. Script with #SBATCH --gpus-per-node=h200:8 inside header (empty sbatch_args)
    gpu_script = tmp_path / "h200_8x.sh"
    gpu_script.write_text("#!/bin/bash\n#SBATCH --nodes=1\n#SBATCH --gpus-per-node=h200:8\n#SBATCH --time=00:10:00\n")
    req = extract_request_summary(_make_sub("rocky", {"account": "def-me"}, gpu_script))
    assert req.gpu_model == "h200" and req.gpu_count == 8 and req.nodes == 1

    # 2. Strict _gpu vs _cpu account matching: GPU job MUST match _gpu (never _cpu),
    #    and cluster with ONLY _cpu account is eliminated for GPU jobs!
    now = datetime.datetime(2026, 12, 11, 12, 0, 0, tzinfo=datetime.timezone.utc)
    subs = {
        "cpu_acct_only": [_make_sub("cpu_acct_only", {"account": "def-me"}, gpu_script)],
        "has_both_accts": [_make_sub("has_both_accts", {"account": "def-me"}, gpu_script)],
        "wrong_gpu_count": [_make_sub("wrong_gpu_count", {"account": "def-me"}, gpu_script)],
    }
    intel = {
        "cpu_acct_only": CachedClusterIntel(
            fetched_at=now, online=True,
            fairshare={"def-me_cpu": AccountFairshare("def-me_cpu", 1000, 10.0, 5.0, "def")},
            usable_gpus={"h200": 16},
            partition_caps=[PartitionCap("gpu_h200", 24 * 3600, 20, "h200", 8, 64, 512000)],
        ),
        "has_both_accts": CachedClusterIntel(
            fetched_at=now, online=True,
            fairshare={
                "def-me_cpu": AccountFairshare("def-me_cpu", 1000, 10.0, 99.0, "def"),
                "def-me_gpu": AccountFairshare("def-me_gpu", 1000, 50.0, 2.5, "def"),
            },
            usable_gpus={"h200": 16},
            partition_caps=[PartitionCap("gpu_h200", 24 * 3600, 20, "h200", 8, 64, 512000)],
        ),
        "wrong_gpu_count": CachedClusterIntel(
            fetched_at=now, online=True,
            fairshare={"def-me_gpu": AccountFairshare("def-me_gpu", 1000, 10.0, 5.0, "def")},
            usable_gpus={"h200": 4},
            partition_caps=[PartitionCap("gpu_h200", 24 * 3600, 20, "h200", 4, 64, 512000)],  # only 4/node, want 8/node!
        ),
    }
    surv, elim = evaluate_and_rank(subs, intel, outcomes_by_cluster={}, now_utc=now)
    assert [s.submission.cluster for s in surv] == ["has_both_accts"]
    assert surv[0].fairshare is not None and surv[0].fairshare.account == "def-me_gpu"
    elim_map = {e.submission.cluster: e.eliminated_reason for e in elim}
    assert "CPU-only" in (elim_map["cpu_acct_only"] or "")
    assert "8x h200/node" in (elim_map["wrong_gpu_count"] or "")

    # 3. CPU-only job (0 GPUs) MUST eliminate GPU-only cluster!
    cpu_script = tmp_path / "cpu.sh"
    cpu_script.write_text("#!/bin/bash\n#SBATCH --cpus-per-task=2\n#SBATCH --time=00:10:00\n")
    surv_c, elim_c = evaluate_and_rank(
        {"gpu_only": [_make_sub("gpu_only", {"account": "def-me"}, cpu_script)]},
        {"gpu_only": intel["has_both_accts"]},
        outcomes_by_cluster={}, now_utc=now,
    )
    assert surv_c == []
    assert "GPU-only cluster" in (elim_c[0].eliminated_reason or "")


# ---------------------------------------------------------------------------
# Strict advisor validation invariants & retry loop tests
# ---------------------------------------------------------------------------


def test_advisor_validation_rejects_all_bad_llm_outputs():
    expected = ["vulcan", "rorqual"]

    # 1. Garbage non-JSON
    with pytest.raises(ValueError, match="Invalid JSON"):
        validate_advisor_response("I think vulcan is nice!", expected)

    # 2. Missing cluster in scores
    with pytest.raises(ValueError, match="Expected exactly 2"):
        validate_advisor_response(
            '{"scores": [{"index": 0, "cluster": "vulcan", "score": 8.0, "reason": "good"}], '
            '"chosen_index": 0, "summary": "pick vulcan"}',
            expected,
        )

    # 3. Hallucinated / eliminated cluster name
    with pytest.raises(ValueError, match="must have cluster='rorqual'"):
        validate_advisor_response(
            '{"scores": [{"index": 0, "cluster": "vulcan", "score": 8.0, "reason": "good"}, '
            '{"index": 1, "cluster": "fir", "score": 5.0, "reason": "hallucinated"}], '
            '"chosen_index": 0, "summary": "pick vulcan"}',
            expected,
        )

    # 4. Score out of [0, 10]
    with pytest.raises(ValueError, match="Schema validation"):
        validate_advisor_response(
            '{"scores": [{"index": 0, "cluster": "vulcan", "score": 15.0, "reason": "good"}, '
            '{"index": 1, "cluster": "rorqual", "score": 5.0, "reason": "ok"}], '
            '"chosen_index": 0, "summary": "pick vulcan"}',
            expected,
        )

    # 5. Self-contradiction: scores vulcan 9.0, rorqual 3.0, but chooses rorqual (index 1)!
    with pytest.raises(ValueError, match="Self-contradiction"):
        validate_advisor_response(
            '{"scores": [{"index": 0, "cluster": "vulcan", "score": 9.0, "reason": "best"}, '
            '{"index": 1, "cluster": "rorqual", "score": 3.0, "reason": "worse"}], '
            '"chosen_index": 1, "summary": "pick rorqual anyway"}',
            expected,
        )

    # 6. Extra unexpected keys forbidden
    with pytest.raises(ValueError, match="Schema validation"):
        validate_advisor_response(
            '{"scores": [{"index": 0, "cluster": "vulcan", "score": 9.0, "reason": "best"}, '
            '{"index": 1, "cluster": "rorqual", "score": 3.0, "reason": "worse"}], '
            '"chosen_index": 0, "summary": "pick vulcan", "weird_key": true}',
            expected,
        )


def test_advisor_retry_recovers_on_attempt_2_and_fails_cleanly_after_3():
    expected = ["vulcan", "rorqual"]
    payload = {"survivors": [{"index": 0, "cluster": "vulcan"}, {"index": 1, "cluster": "rorqual"}]}

    # Attempt 1 is self-contradictory, attempt 2 fixes it after receiving error feedback
    replies = iter(
        [
            '{"scores": [{"index": 0, "cluster": "vulcan", "score": 9.0, "reason": "best"}, '
            '{"index": 1, "cluster": "rorqual", "score": 4.0, "reason": "ok"}], '
            '"chosen_index": 1, "summary": "oops"}',
            '{"scores": [{"index": 0, "cluster": "vulcan", "score": 9.0, "reason": "best"}, '
            '{"index": 1, "cluster": "rorqual", "score": 4.0, "reason": "ok"}], '
            '"chosen_index": 0, "summary": "vulcan wins cleanly", "tip": null}',
        ]
    )
    seen_msgs = []

    def _chat(msgs):
        seen_msgs.append(list(msgs))
        return next(replies)

    resp, attempts = call_advisor_with_retries(payload, expected, chat_fn=_chat, max_attempts=3)
    assert attempts == 2
    assert isinstance(resp, AdvisorResponse)
    assert resp.chosen_index == 0
    assert "Self-contradiction" in seen_msgs[1][-1]["content"]

    # Always-garbage LLM raises cleanly after 3 attempts
    calls = 0

    def _always_bad(_msgs):
        nonlocal calls
        calls += 1
        return "not json at all"

    with pytest.raises(ValueError, match="failed validation after 3 attempts"):
        call_advisor_with_retries(payload, expected, chat_fn=_always_bad, max_attempts=3)
    assert calls == 3


# ---------------------------------------------------------------------------
# Alliance-Slurm alignment tests (Soft-MIG, preflight, typed GPU rewrite)
# ---------------------------------------------------------------------------


def test_softmig_shard_discovery_and_denominators():
    sinfo_out = (
        "gpubase_bygpu_b1*|3:00:00|4|gpu:l40s:4(S:0-1),shard:l40s:16(S:0-1)|64|515000\n"
        "gpubase_bygpu_b2|12:00:00|212|gpu:l40s:4(S:0-1)|64|515000\n"
    )
    caps = parse_partition_topology(sinfo_out)
    assert caps[0].shards_per_node == 16
    assert caps[1].shards_per_node == 0
    assert valid_softmig_denominators(4, 16) == [2, 4]
    assert valid_softmig_denominators(4, 0) == []


def test_preflight_catches_shebang_partition_mem_time_and_bad_softmig(tmp_path: Path):
    bad_script = tmp_path / "bad.sh"
    bad_script.write_text("#!/bin/sh\necho hi\n")
    sub = _make_sub("vulcan", {"partition": "gpubase_bygpu_b1", "gres": "gpu:l40s.1:2"}, bad_script)
    warns = preflight_check_submission(sub, intel=_make_intel())
    joined = "\n".join(warns)
    assert "#!/bin/bash" in joined
    assert "--partition" in joined
    assert "--time" in joined
    assert "--mem" in joined
    assert ".1" in joined
    assert "count must be 1" in joined

    good_script = tmp_path / "good.sh"
    good_script.write_text("#!/bin/bash\n#SBATCH --time=1:00:00\n#SBATCH --mem=8G\necho ok\n")
    sub_ok = _make_sub("vulcan", {"gpus-per-node": "l40s:1"}, good_script)
    assert preflight_check_submission(sub_ok, intel=_make_intel()) == []


def test_resolve_bare_gpu_flag_upgrades_to_typed_gpus_per_node():
    intel = _make_intel(gpu_model="l40s")
    assert resolve_bare_gpu_flag({"gpus": "1", "time": "1:00:00"}, intel) == {
        "time": "1:00:00",
        "gpus-per-node": "l40s:1",
    }
    assert resolve_bare_gpu_flag({"gres": "gpu:2"}, intel) == {"gpus-per-node": "l40s:2"}
    # Already typed MIG/GPU flags are untouched
    assert resolve_bare_gpu_flag({"gpus-per-node": "a100_3g.20gb:1"}, intel) == {
        "gpus-per-node": "a100_3g.20gb:1"
    }
    assert resolve_bare_gpu_flag({"gres": "gpu:l40s.4:1"}, intel) == {"gres": "gpu:l40s.4:1"}


# ---------------------------------------------------------------------------
# Kamil's 4 metrics, waking-def, cluster-size impact, running turnover, rollover
# ---------------------------------------------------------------------------


def test_waking_def_not_eliminated_and_beats_hammered_def(tmp_path: Path):
    script = tmp_path / "job.sh"
    script.write_text("#!/bin/bash\n#SBATCH --time=2:00:00\necho hi\n")
    now = datetime.datetime(2026, 12, 11, 12, 0, 0, tzinfo=datetime.timezone.utc)
    subs = {
        "c_waking": [_make_sub("c_waking", {"account": "def-fresh", "time": "2:00:00"}, script)],
        "c_hammered": [_make_sub("c_hammered", {"account": "def-busy", "time": "2:00:00"}, script)],
    }
    intel = {
        "c_waking": CachedClusterIntel(
            fetched_at=now,
            online=True,
            fairshare={
                "def-fresh": AccountFairshare("def-fresh", 1, None, 0.0, "def", sleeping=False, waking_def=True)
            },
            partition_caps=[PartitionCap("cpu_b1", 3 * 3600, 100, None, 0, 64, 256000)],
        ),
        "c_hammered": CachedClusterIntel(
            fetched_at=now,
            online=True,
            fairshare={
                "def-busy": AccountFairshare("def-busy", 5000, 400.0, 0.2, "def", sleeping=False, waking_def=False)
            },
            partition_caps=[PartitionCap("cpu_b1", 3 * 3600, 100, None, 0, 64, 256000)],
        ),
    }
    surv, elim = evaluate_and_rank(subs, intel, outcomes_by_cluster={}, now_utc=now)
    assert len(elim) == 0
    assert [s.submission.cluster for s in surv] == ["c_waking", "c_hammered"]
    assert surv[0].score > surv[1].score


def test_tiny_cluster_soft_eliminated_for_high_node_footprint(tmp_path: Path):
    script = tmp_path / "job.sh"
    script.write_text("#!/bin/bash\n#SBATCH --time=4:00:00\necho hi\n")
    now = datetime.datetime(2026, 12, 11, 12, 0, 0, tzinfo=datetime.timezone.utc)
    # Requesting 3 nodes on a 10-node cluster = 30% footprint (> 20% soft cap!) vs 3/200 = 1.5%
    args = {"nodes": 3, "gres": "gpu:l40s:4", "time": "4:00:00"}
    subs = {
        "tiny_cluster": [_make_sub("tiny_cluster", args, script)],
        "big_cluster": [_make_sub("big_cluster", args, script)],
    }
    intel = {
        "tiny_cluster": CachedClusterIntel(
            fetched_at=now,
            online=True,
            fairshare={"aip-x": AccountFairshare("aip-x", 10000, 30.0, 3.0, "aip")},
            usable_gpus={"l40s": 12},
            partition_caps=[PartitionCap("gpu_b2", 12 * 3600, 10, "l40s", 4, 64, 512000)],
        ),
        "big_cluster": CachedClusterIntel(
            fetched_at=now,
            online=True,
            fairshare={"aip-x": AccountFairshare("aip-x", 10000, 40.0, 2.5, "aip")},
            usable_gpus={"l40s": 20},
            partition_caps=[PartitionCap("gpu_b2", 12 * 3600, 200, "l40s", 4, 64, 512000)],
        ),
    }
    surv, elim = evaluate_and_rank(subs, intel, outcomes_by_cluster={}, now_utc=now)
    assert [s.submission.cluster for s in surv] == ["big_cluster"]
    assert any(
        e.submission.cluster == "tiny_cluster" and "30%" in (e.eliminated_reason or "")
        for e in elim
    )


def test_kamil_competing_queue_and_running_turnover_are_pii_free_and_accurate(tmp_path: Path):
    acct_fs = {
        "rrg-high": AccountFairshare("rrg-high", 50000, 10.0, 8.0, "rrg"),
        "def-low": AccountFairshare("def-low", 5000, 300.0, 0.2, "def"),
    }
    squeue_pd = (
        "gpubase_bygpu_b1|rrg-high\n"
        "gpubase_bygpu_b1|rrg-high\n"
        "gpubase_bygpu_b3|def-low\n"
        "gpubase_bygpu_b3|def-low\n"
        "gpubase_bygpu_b3|def-low\n"
    )
    buckets = parse_competing_queue(squeue_pd, acct_fs)
    # Verify zero other-group account names in bucket repr!
    assert "rrg-high" not in str(buckets) and "def-low" not in str(buckets)

    squeue_r = (
        "gpubase_bygpu_b1|0:45:00|2|gpu:l40s:4\n"     # frees in <1h (2 nodes, 8 gpus)
        "gpubase_bygpu_b2|2:30:00|1|gpu:l40s:4\n"     # frees in <3h (1 node, 4 gpus)
        "gpubase_bygpu_b5|3-00:00:00|5|gpu:l40s:4\n"  # locked >12h (5 nodes)
    )
    turnover = parse_running_turnover(squeue_r)
    by_p = {t.partition: t for t in turnover}
    assert by_p["gpubase_bygpu_b1"].gpus_free_1h == 8
    assert by_p["gpubase_bygpu_b2"].gpus_free_3h == 4
    assert by_p["gpubase_bygpu_b5"].nodes_locked_gt12h == 5

    # Verify Kamil's 4 metrics in selector: our LevelFS=2.0 sits behind 2 rrg-high jobs, ahead of 3 def-low jobs -> rank 3/5!
    script = tmp_path / "job.sh"
    script.write_text("#!/bin/bash\n#SBATCH --time=24:00:00\necho hi\n")
    now = datetime.datetime(2026, 12, 11, 12, 0, 0, tzinfo=datetime.timezone.utc)
    intel = {
        "vulcan": CachedClusterIntel(
            fetched_at=now,
            online=True,
            fairshare={"aip-me": AccountFairshare("aip-me", 10000, 50.0, 2.0, "aip")},
            usable_gpus={"l40s": 4},
            partition_caps=[
                PartitionCap("gpubase_bygpu_b1", 3 * 3600, 230, "l40s", 4, 64, 512000),
                PartitionCap("gpubase_bygpu_b2", 12 * 3600, 215, "l40s", 4, 64, 512000),
                PartitionCap("gpubase_bygpu_b3", 24 * 3600, 147, "l40s", 4, 64, 512000),
                PartitionCap("gpubase_bygpu_b5", 7 * 86400, 30, "l40s", 4, 64, 512000),
            ],
            competing_queue=buckets,
            running_turnover=turnover,
        )
    }
    subs = {"vulcan": [_make_sub("vulcan", {"account": "aip-me", "gres": "gpu:l40s:4", "time": "24:00:00"}, script)]}
    surv, _ = evaluate_and_rank(subs, intel, outcomes_by_cluster={}, now_utc=now)
    assert surv[0].eligible_nodes == 147
    assert surv[0].competing_jobs == 5
    assert surv[0].rank_in_competing == 3  # 2 higher-LevelFS jobs ahead + 1
    assert surv[0].gpus_free_3h == 12      # 8 from b1 + 4 from b2
    assert surv[0].running_nodes == 8


def test_jobid_rollover_dedup_by_date(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("cluv.cache._get_cache_dir", lambda: tmp_path)
    d1 = datetime.datetime(2024, 1, 10, 12, 0, tzinfo=datetime.timezone.utc)
    d2 = datetime.datetime(2026, 8, 10, 12, 0, tzinfo=datetime.timezone.utc)
    # Same job_id after Narval MaxJobId rollover on different dates -> keep both!
    record_cluster_outcome(ClusterOutcome("narval", 12345, d1, 100.0))
    record_cluster_outcome(ClusterOutcome("narval", 12345, d2, 200.0))
    record_cluster_outcome(ClusterOutcome("narval", 12345, d2, 200.0))  # duplicate same day ignored
    assert len(get_cluster_outcomes("narval")) == 2


def test_kamil_active_default_share_substitution():
    from cluv.slurm import apply_waking_default_shares, infer_active_default_shares

    # Cluster has active def-*_gpu accounts with RawShares=10000 and def-*_cpu with RawShares=2500.
    # Our sleeping def-me_gpu had RawShares=1 and decayed recent usage giving raw LevelFS=0.0002 ->
    # waking with active_share=10000 gives EXACT post-submission LevelFS = 0.0002 * 10000 = 2.0 (50% used)!
    all_accts = {
        "def-other1_gpu": AccountFairshare("def-other1_gpu", 10000, 60.0, 1.67, "def"),
        "def-other2_gpu": AccountFairshare("def-other2_gpu", 10000, 120.0, 0.83, "def"),
        "def-other1_cpu": AccountFairshare("def-other1_cpu", 2500, 40.0, 2.5, "def"),
        "def-me_gpu": AccountFairshare("def-me_gpu", 1, None, 0.0002, "def", sleeping=False, waking_def=True),
        "def-fresh_cpu": AccountFairshare("def-fresh_cpu", 1, None, 1e4, "def", sleeping=False, waking_def=True),
    }
    shares = infer_active_default_shares(all_accts)
    assert shares == {"_gpu": 10000, "_cpu": 2500}

    own = {"def-me_gpu": all_accts["def-me_gpu"], "def-fresh_cpu": all_accts["def-fresh_cpu"]}
    woken = apply_waking_default_shares(own, shares)
    assert woken["def-me_gpu"].raw_shares == 10000
    assert abs(woken["def-me_gpu"].scaled_levelfs - 2.0) < 1e-4
    assert abs((woken["def-me_gpu"].percent_use or 0) - 50.0) < 1e-2
    assert woken["def-me_gpu"].waking_def is True
    assert woken["def-fresh_cpu"].raw_shares == 2500
    assert woken["def-fresh_cpu"].scaled_levelfs == 1e4


def test_with_comment_and_data_env_builds_valid_sbatch_command(tmp_path: Path, monkeypatch):
    """Regression test for Karim's crash: get_cluster_job_script_path() argument order."""
    from cluv.cli import submit as submit_mod

    script = tmp_path / "proj" / "scripts" / "job.sh"
    (tmp_path / "proj" / "scripts").mkdir(parents=True)
    script.write_text("#!/bin/bash\necho hi\n")
    (tmp_path / "proj" / "pyproject.toml").write_text(
        "[tool.cluv]\nresults_path = \"$SCRATCH/logs/test\"\n\n[tool.cluv.clusters.killarney]\n"
        "project_dir = \"$SCRATCH/repos/test\"\n"
        'sbatch_args = { account = "def-test" }\n'
    )
    monkeypatch.chdir(tmp_path / "proj")
    monkeypatch.setattr(submit_mod, "get_cluv_config", lambda: __import__("cluv.config", fromlist=["load_cluv_config"]).load_cluv_config(tmp_path / "proj" / "pyproject.toml"))

    sub = _make_sub("killarney", {"account": "def-test", "time": "1:00:00"}, script)
    rebuilt = submit_mod._with_comment_and_data_env(
        sub, comment_tag="dirty-cluv:score=1.0", data_dir_resolved="/scratch/data", intel=None
    )
    # Must not raise TypeError and must produce a valid sbatch command with the comment
    assert "sbatch" in rebuilt.sbatch_command
    assert "dirty-cluv:score=1.0" in rebuilt.sbatch_command
    assert "CLUV_DATA_DIR" in rebuilt.sbatch_command
