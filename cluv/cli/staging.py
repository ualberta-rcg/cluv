"""Home-cluster data staging (diff-rsync over SSH ControlMaster) & crash-safe cleanup ledger.

Key guarantees:
  1. Locality-first: if the winning cluster IS `home_cluster`, ZERO data copy
     is performed and `CLUV_DATA_DIR` points directly to the local `data_dir`.
  2. Remote staging (winner ONLY): reuses SSH ControlMaster multiplexing via
     `rsync -e "ssh ..."`, transfers only the diff (`--update --partial
     --delete-delay`), and records a `RemoteStagingRecord` in `cluv_cache.yaml`.
  3. Crash-safe reconciliation: on subsequent runs (`status`/`sync`/`submit`/
     `clean`), finished remote jobs have their diff/results fetched back to
     `home_cluster` FIRST (`state -> "fetched"`), and remote `$SCRATCH` data is
     ONLY reaped once zero `"active"` jobs on that cluster (or any cluster
     sharing its filesystem, e.g. `trillium`/`trillium-gpu`) still need it!
  4. Optional tiny 1-CPU setup job (`setup_cluster_via_job`) so heavy `uv sync`
     work stays off remote login nodes when configured.
"""

from __future__ import annotations

import logging
import os
import shlex
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from cluv.cache import (
    ProjectStateOnCluster,
    RemoteStagingRecord,
    add_staging_record,
    get_staging_records,
    read_cache,
    update_staging_record_state,
    write_cache,
)
from cluv.cli.sync import (
    CLUSTERS_SHARING_A_FILESYSTEM,
    expandvars,
    fetch_results,
)
from cluv.config import CluvConfig, get_cluv_config
from cluv.remote import Remote, get_multiplexing_options_to_use, run
from cluv.slurm import TERMINAL_JOB_STATES, get_job_states_with_sacct
from cluv.utils import console, current_cluster, find_pyproject

logger = logging.getLogger(__name__)


def resolve_home_cluster(config: CluvConfig | None = None) -> str | None:
    cfg = config or get_cluv_config()
    return cfg.home_cluster or current_cluster()


def dir_size_bytes(path: Path) -> int:
    """Compute total size of `path` in bytes (follows symlinks cleanly)."""
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for root, _dirs, files in os.walk(path):
        for fname in files:
            fpath = Path(root) / fname
            try:
                total += fpath.stat().st_size
            except OSError:
                continue
    return total


def _rsync_ssh_arg(hostname: str) -> str:
    """Build `-e 'ssh <multiplexing opts>'` so rsync reuses the ControlMaster tunnel."""
    opts = get_multiplexing_options_to_use(hostname)
    return " ".join(["ssh", *(shlex.quote(o) for o in opts)])


def _shared_fs_peers(cluster: str) -> set[str]:
    peers = {cluster}
    for group in CLUSTERS_SHARING_A_FILESYSTEM:
        if cluster in group:
            peers.update(group)
    return peers


def _is_remote_path_still_needed(cluster: str, remote_data_path: str) -> bool:
    """Return True if any active job on `cluster` (or a shared-FS peer) still uses this path."""
    peers = _shared_fs_peers(cluster)
    for rec in get_staging_records(state="active"):
        if rec.cluster in peers and rec.remote_data_path == remote_data_path:
            return True
    return False


async def stage_data_dir_to_winner(
    local_data_dir: Path,
    cluster: str,
    remote: Remote | None,
    config: CluvConfig,
) -> tuple[str, int]:
    """Ensure `local_data_dir` is available on `cluster`. Returns `(resolved_path, staged_bytes)`.

    When `remote is None` or `cluster == resolve_home_cluster(config)`, performs ZERO copy.
    Otherwise diff-rsyncs over the ControlMaster SSH tunnel into `$SCRATCH/cluv-data/<project>`.
    """
    home = resolve_home_cluster(config)
    size_bytes = dir_size_bytes(local_data_dir)
    if remote is None or (home is not None and cluster == home):
        logger.info("Winner %s is home cluster; skipping data copy (%s).", cluster, local_data_dir)
        return str(local_data_dir), 0

    project_name = find_pyproject().parent.name
    remote_template = config.remote_data_path or f"$SCRATCH/cluv-data/{project_name}"
    resolved = str(await expandvars(remote, PurePosixPath(remote_template)))
    await remote.run(f"mkdir -p {shlex.quote(resolved)}", hide=True)

    ssh_cmd = _rsync_ssh_arg(remote.hostname)
    await run(
        (
            "rsync",
            "--archive",
            "--compress",
            "--update",
            "--partial",
            "--delete-delay",
            "--copy-links",
            "--chmod=u+w",
            "--exclude=.git",
            "--exclude=.datalad",
            "--exclude=.git.bak",
            "-e",
            ssh_cmd,
            f"{local_data_dir}/",
            f"{remote.hostname}:{resolved}/",
        ),
        _display=True,
    )

    cache = read_cache()
    ps = cache.project_states.get(cluster) or ProjectStateOnCluster()
    ps.staged_data_bytes = size_bytes
    ps.staged_data_path = resolved
    ps.last_used_at = datetime.now(tz=timezone.utc)
    cache.project_states[cluster] = ps
    write_cache(cache)

    return resolved, size_bytes


async def record_remote_job_staging(
    cluster: str,
    job_id: int,
    remote_data_path: str | None,
    remote_results_path: str,
    staged_bytes: int,
) -> None:
    add_staging_record(
        RemoteStagingRecord(
            cluster=cluster,
            job_id=job_id,
            remote_data_path=remote_data_path,
            remote_results_path=remote_results_path,
            staged_bytes=staged_bytes,
            submitted_at=datetime.now(tz=timezone.utc),
            state="active",
        )
    )


async def reconcile_staging_ledger(
    cluster_to_remote: dict[str, Remote | None],
    *,
    auto_cleanup: bool = False,
    dry_run: bool = False,
) -> tuple[int, int]:
    """Crash-safe reconciliation: fetch results for finished remote jobs, then safely reap stale data.

    Never deletes a remote staging directory while ANY active job on that cluster
    (or any shared-filesystem sibling) still references it, and never deletes
    results before `fetch_results()` completes cleanly.

    Returns `(n_fetched, n_cleaned)`.
    """
    config = get_cluv_config()
    active_recs = get_staging_records(state="active")
    by_cluster: dict[str, list[RemoteStagingRecord]] = {}
    for rec in active_recs:
        if rec.cluster in cluster_to_remote and cluster_to_remote[rec.cluster] is not None:
            by_cluster.setdefault(rec.cluster, []).append(rec)

    n_fetched = 0
    for cluster, recs in by_cluster.items():
        remote = cluster_to_remote[cluster]
        if remote is None:
            continue
        job_ids = [r.job_id for r in recs]
        try:
            states = await get_job_states_with_sacct(remote, job_ids)
        except Exception as exc:
            logger.debug("Ledger sacct check skipped for %s: %s", cluster, exc)
            continue

        cache = read_cache()
        ps = cache.project_states.get(cluster) or ProjectStateOnCluster()
        for rec, state in zip(recs, states):
            if state not in TERMINAL_JOB_STATES:
                continue
            if dry_run:
                console.print(
                    f"[cyan][dry-run] Would fetch results for finished job {rec.job_id} on {cluster}[/cyan]"
                )
                continue
            try:
                await fetch_results(
                    remote, config, ps, PurePosixPath(rec.remote_results_path)
                )
                cache2 = read_cache()
                cache2.project_states[cluster] = ps
                write_cache(cache2)
                update_staging_record_state(cluster, rec.job_id, "fetched")
                n_fetched += 1
            except Exception as exc:
                logger.warning("Failed to fetch results for %s:%s: %s", cluster, rec.job_id, exc)

    # Reap fetched records that are safe to clean (age > cleanup_remote_data_days or auto_cleanup)
    n_cleaned = 0
    now = datetime.now(tz=timezone.utc)
    for rec in get_staging_records(state="fetched"):
        remote = cluster_to_remote.get(rec.cluster)
        if remote is None or not rec.remote_data_path:
            continue
        age_days = (now - rec.submitted_at).total_seconds() / 86400.0
        if not auto_cleanup and age_days < config.cleanup_remote_data_days:
            continue
        if _is_remote_path_still_needed(rec.cluster, rec.remote_data_path):
            continue
        if dry_run:
            console.print(
                f"[cyan][dry-run] Would remove remote staged data {rec.cluster}:{rec.remote_data_path}[/cyan]"
            )
            continue
        try:
            await remote.run(f"rm -rf {shlex.quote(rec.remote_data_path)}", hide=True, warn=True)
            update_staging_record_state(rec.cluster, rec.job_id, "cleaned")
            cache3 = read_cache()
            if rec.cluster in cache3.project_states:
                cache3.project_states[rec.cluster].staged_data_bytes = 0
                cache3.project_states[rec.cluster].staged_data_path = None
                write_cache(cache3)
            n_cleaned += 1
        except Exception as exc:
            logger.warning("Failed to clean %s:%s: %s", rec.cluster, rec.remote_data_path, exc)

    return n_fetched, n_cleaned


def format_disconnected_ledger_reminders(connected_clusters: set[str]) -> list[str]:
    """Return actionable reminder lines for remote staging entries on disconnected clusters.

    Because dirty-cluv runs on the login node over SSH ControlMaster tunnels,
    finished remote jobs cannot be fetched/cleaned until the user logs back in
    to those clusters.
    """
    pending_by_cluster: dict[str, int] = {}
    for rec in get_staging_records():
        if rec.state in ("active", "fetched") and rec.cluster not in connected_clusters:
            pending_by_cluster[rec.cluster] = pending_by_cluster.get(rec.cluster, 0) + 1
    lines = []
    for cluster, count in sorted(pending_by_cluster.items()):
        lines.append(
            f"Pending remote state on {cluster} ({count} job(s)) — run `dirty-cluv login {cluster}` "
            "to fetch results & clean up remote $SCRATCH."
        )
    return lines


async def setup_cluster_via_job(
    cluster: str,
    remote: Remote | None,
    account: str | None = None,
) -> int | None:
    """Submit a tiny 1-CPU / 15-min Slurm job on `cluster` to run `uv sync` off the login node."""
    config = get_cluv_config()
    cluster_cfg = config.get_cluster_config(cluster)
    project_dir = cluster_cfg.project_dir
    if project_dir is None:
        local_dir = find_pyproject().parent
        project_dir = PurePosixPath("$HOME") / local_dir.name
    acct_flag = f"--account={shlex.quote(account)} " if account else ""
    inner = (
        f"sbatch --parsable --job-name=cluv-setup {acct_flag}"
        f"--cpus-per-task=1 --mem=4G --time=00:15:00 --output=/dev/null "
        f"--wrap='cd {project_dir} && uv sync'"
    )
    cmd = f"bash --login -c {shlex.quote(inner)}"
    res = (
        await remote.run(cmd, hide=True, warn=True)
        if remote is not None
        else await run(tuple(shlex.split(cmd)), hide=True, warn=True)
    )
    if res.returncode != 0:
        logger.warning("Setup job submission failed on %s: %s", cluster, res.stderr.strip())
        return None
    try:
        return int(res.stdout.strip().split(";")[0])
    except ValueError:
        return None
