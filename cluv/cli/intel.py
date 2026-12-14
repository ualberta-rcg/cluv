"""Light, user-visible cluster intel collector (single SSH round-trip per cluster, 15m cache).

Collects ONLY non-harmful, user-visible info (zero usernames, zero job names,
zero slurmdbd history scans, degrades gracefully under `PrivateData=jobs`):
  1. `sshare2 -n` (own accounts -> Scaled_LevelFS, %Use, RawShares, waking def)
  2. `sshare -l --parsable2 --noheader` (account rows only, NO `-a` -> used in
     memory to bin competing pending jobs by LevelFS; other accounts are NEVER saved!)
  3. Usable GPUs (optional local MOTD cache or `scontrol -o show nodes` heuristic)
     + `sinfo` GPU idle/total counts
  4. Partition hardware, walltime & Soft-MIG shard inventory (`sinfo`)
  5. Active / upcoming maintenance reservations (`sinfo -T`)
  6. User's own queue states (`squeue -u $USER`)
  7. Storage quotas (`diskusage_report` or `disk-quota`)
  8. Anonymized competing pending queue buckets (`squeue -h -t PD -o "%P|%a"`)
     and running turnover (`squeue -h -t R -o "%P|%L|%D|%b"`) for Kamil's 4 metrics
"""

from __future__ import annotations

import asyncio
import logging
import shlex
from datetime import datetime, timedelta, timezone

from cluv.cache import (
    INTEL_CACHE_DURATION,
    CachedClusterIntel,
    get_cached_cluster_intel,
    save_cluster_intel,
)
from cluv.remote import Remote, run
from cluv.slurm import (
    apply_waking_default_shares,
    infer_active_default_shares,
    parse_competing_queue,
    parse_disk_quota,
    parse_diskusage_report,
    parse_partition_topology,
    parse_reservations,
    parse_running_turnover,
    parse_sinfo_nodes,
    parse_squeue_states,
    parse_sshare2,
    parse_sshare_fallback,
    parse_usable_gpus,
)

logger = logging.getLogger(__name__)

_SEP = "---DIRTY-CLUV-INTEL---"
INTEL_TIMEOUT_SECONDS = 25.0

_INTEL_SCRIPT = f"""
sshare2 -n 2>/dev/null; echo {_SEP}
sshare -l --parsable2 --noheader -o Account,User,RawShares,NormShares,RawUsage,NormUsage,LevelFS 2>/dev/null; echo {_SEP}
(if [ -n "${{CLUV_MOTD_PATH:-}}" ] && [ -r "$CLUV_MOTD_PATH" ]; then cat "$CLUV_MOTD_PATH"; elif ls /run/*-motd/cluster >/dev/null 2>&1; then cat /run/*-motd/cluster 2>/dev/null; else timeout 5 scontrol -o show nodes 2>/dev/null; fi); echo {_SEP}
sinfo --noheader -N -o "%N %t %G" 2>/dev/null | sort -u | grep -i gpu; echo {_SEP}
sinfo -h -o "%P|%l|%D|%G|%c|%m" 2>/dev/null | sort -u; echo {_SEP}
sinfo -T -h -o "%n|%S|%E|%T|%D|%N" 2>/dev/null; echo {_SEP}
squeue -u "$USER" -h -r -o %T 2>/dev/null; echo {_SEP}
(timeout 2 diskusage_report 2>/dev/null || timeout 2 disk-quota 2>/dev/null); echo {_SEP}
timeout 5 squeue -h -t PD -o "%P|%a" 2>/dev/null; echo {_SEP}
timeout 5 squeue -h -t R -o "%P|%L|%D|%b" 2>/dev/null; echo {_SEP}
"""


def parse_intel_bundle(raw: str, fetched_at: datetime | None = None) -> CachedClusterIntel:
    """Parse the batched intel script stdout into a PII-free CachedClusterIntel."""
    now = fetched_at or datetime.now(tz=timezone.utc)
    parts = raw.split(_SEP)
    while len(parts) < 10:
        parts.append("")
    (
        sshare2_out,
        sshare_all_out,
        usable_out,
        sinfo_gpu_out,
        topo_out,
        resv_out,
        squeue_own_out,
        storage_out,
        squeue_pd_out,
        squeue_r_out,
    ) = parts[:10]

    # Own accounts' fairshare (prefer sshare2's Scaled_LevelFS; fall back to sshare -l).
    # For sleeping def-* accounts (RawShares == 1), substitute the active default account share
    # observed on this cluster so Scaled_LevelFS reflects true post-submission priority!
    own_fs = parse_sshare2(sshare2_out)
    all_acct_fs = parse_sshare_fallback(sshare_all_out)
    active_def_shares = infer_active_default_shares(all_acct_fs or own_fs)
    fairshare = apply_waking_default_shares(own_fs if own_fs else all_acct_fs, active_def_shares)

    # Build PII-free competing queue buckets in memory, then discard all_acct_fs!
    all_acct_woken = apply_waking_default_shares(all_acct_fs or own_fs, active_def_shares)
    competing_queue = parse_competing_queue(squeue_pd_out, all_acct_woken)
    running_turnover = parse_running_turnover(squeue_r_out)

    usable_gpus = parse_usable_gpus(usable_out)
    gpu_idle_total = parse_sinfo_nodes(sinfo_gpu_out)
    total_gpus = {k.lower(): tot for k, (_idle, tot) in gpu_idle_total.items()}
    if "gpu" in usable_gpus and len(total_gpus) == 1:
        only_model = next(iter(total_gpus))
        usable_gpus = {only_model: usable_gpus["gpu"], "gpu": usable_gpus["gpu"]}
    elif not usable_gpus and gpu_idle_total:
        usable_gpus = {k.lower(): idle for k, (idle, _tot) in gpu_idle_total.items()}

    partition_caps = parse_partition_topology(topo_out)
    reservations = parse_reservations(resv_out)
    own_states = parse_squeue_states(squeue_own_out)

    storage = parse_diskusage_report(storage_out)
    if storage.home_quota == 0 and storage.scratch_quota == 0:
        storage = parse_disk_quota(storage_out)

    return CachedClusterIntel(
        fetched_at=now,
        online=True,
        fairshare=fairshare,
        usable_gpus=usable_gpus,
        total_gpus=total_gpus,
        storage=storage,
        own_job_states=own_states,
        partition_caps=partition_caps,
        reservations=reservations,
        competing_queue=competing_queue,
        running_turnover=running_turnover,
    )


async def fetch_cluster_intel(
    cluster: str,
    remote: Remote | None,
    *,
    force: bool = False,
    ttl: timedelta = INTEL_CACHE_DURATION,
    timeout: float = INTEL_TIMEOUT_SECONDS,
) -> CachedClusterIntel:
    """Fetch light cluster intel (returning fresh cache unless `force=True`)."""
    if not force:
        cached = get_cached_cluster_intel(cluster, ttl=ttl)
        if cached is not None:
            return cached

    cmd = f"bash -l -c {shlex.quote(_INTEL_SCRIPT)}"
    try:
        if remote is not None:
            raw = await asyncio.wait_for(
                remote.get_output(cmd, hide=True, warn=True, display=False),
                timeout=timeout,
            )
        else:
            res = await asyncio.wait_for(
                run(tuple(shlex.split(cmd)), hide=True),
                timeout=timeout,
            )
            raw = res.stdout
    except Exception as exc:
        logger.warning("Could not fetch intel from %s: %s", cluster, exc)
        return CachedClusterIntel(
            fetched_at=datetime.now(tz=timezone.utc),
            online=False,
        )

    intel = parse_intel_bundle(raw)
    save_cluster_intel(cluster, intel)
    return intel


async def fetch_all_cluster_intel(
    cluster_to_remote: dict[str, Remote | None],
    *,
    force: bool = False,
    ttl: timedelta = INTEL_CACHE_DURATION,
) -> dict[str, CachedClusterIntel]:
    """Fetch intel for all clusters in parallel."""
    items = list(cluster_to_remote.items())
    results = await asyncio.gather(
        *(fetch_cluster_intel(c, r, force=force, ttl=ttl) for c, r in items),
        return_exceptions=True,
    )
    out: dict[str, CachedClusterIntel] = {}
    for (cluster, _remote), res in zip(items, results):
        if isinstance(res, CachedClusterIntel):
            out[cluster] = res
        else:
            logger.warning("Intel error on %s: %s", cluster, res)
            out[cluster] = CachedClusterIntel(
                fetched_at=datetime.now(tz=timezone.utc), online=False
            )
    return out
