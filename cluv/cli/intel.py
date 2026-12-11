"""Light, user-visible cluster intel collector (single SSH round-trip per cluster).

Collects ONLY non-harmful, user-visible info (Privacy-Mode safe, zero user
enumeration, zero slurmdbd history scans):
  1. `sshare2 -n` (fallback `sshare -l` without `-a`) -> Scaled_LevelFS, %Use, RawShares
  2. Usable GPUs (optional local MOTD cache or `scontrol -o show nodes` heuristic)
     + `sinfo` GPU idle/total counts
  3. Partition hardware & walltime capabilities (`sinfo -h -o "%P|%l|%D|%G|%c|%m"`)
  4. Active / upcoming reservations (`sinfo -T`) -> catches maintenance windows!
  5. User's own queue states (`squeue -u $USER`)
  6. Storage quotas (`diskusage_report` or `disk-quota`)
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
    parse_disk_quota,
    parse_diskusage_report,
    parse_partition_topology,
    parse_reservations,
    parse_sinfo_nodes,
    parse_squeue_states,
    parse_sshare2,
    parse_sshare_fallback,
    parse_usable_gpus,
)

logger = logging.getLogger(__name__)

_SEP = "---DIRTY-CLUV-INTEL---"
INTEL_TIMEOUT_SECONDS = 20.0

_INTEL_SCRIPT = f"""
(sshare2 -n 2>/dev/null || sshare -l --parsable2 --noheader -o Account,User,RawShares,NormShares,RawUsage,NormUsage,LevelFS 2>/dev/null); echo {_SEP}
(if [ -n "${{CLUV_MOTD_PATH:-}}" ] && [ -r "$CLUV_MOTD_PATH" ]; then cat "$CLUV_MOTD_PATH"; elif ls /run/*-motd/cluster >/dev/null 2>&1; then cat /run/*-motd/cluster 2>/dev/null; else timeout 5 scontrol -o show nodes 2>/dev/null; fi); echo {_SEP}
sinfo --noheader -N -o "%N %t %G" 2>/dev/null | sort -u | grep -i gpu; echo {_SEP}
sinfo -h -o "%P|%l|%D|%G|%c|%m" 2>/dev/null | sort -u; echo {_SEP}
sinfo -T -h -o "%n|%S|%E|%T|%D|%N" 2>/dev/null; echo {_SEP}
squeue -u "$USER" -h -r -o %T 2>/dev/null; echo {_SEP}
(timeout 2 diskusage_report 2>/dev/null || timeout 2 disk-quota 2>/dev/null); echo {_SEP}
"""


def parse_intel_bundle(raw: str, fetched_at: datetime | None = None) -> CachedClusterIntel:
    """Parse the batched intel script stdout into a CachedClusterIntel."""
    now = fetched_at or datetime.now(tz=timezone.utc)
    parts = raw.split(_SEP)
    while len(parts) < 7:
        parts.append("")
    (
        sshare_out,
        usable_out,
        sinfo_gpu_out,
        topo_out,
        resv_out,
        squeue_out,
        storage_out,
    ) = parts[:7]

    fairshare = parse_sshare2(sshare_out) or parse_sshare_fallback(sshare_out)
    usable_gpus = parse_usable_gpus(usable_out)
    gpu_idle_total = parse_sinfo_nodes(sinfo_gpu_out)
    total_gpus = {k.lower(): tot for k, (_idle, tot) in gpu_idle_total.items()}
    # If MOTD gave aggregate 'gpu' usable count and cluster has 1 GPU model, map it
    if "gpu" in usable_gpus and len(total_gpus) == 1:
        only_model = next(iter(total_gpus))
        usable_gpus = {only_model: usable_gpus["gpu"], "gpu": usable_gpus["gpu"]}
    elif not usable_gpus and gpu_idle_total:
        usable_gpus = {k.lower(): idle for k, (idle, _tot) in gpu_idle_total.items()}

    partition_caps = parse_partition_topology(topo_out)
    reservations = parse_reservations(resv_out)
    own_states = parse_squeue_states(squeue_out)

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
