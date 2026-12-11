import asyncio
import logging

from cluv.cache import DisabledCluster, get_disabled_clusters
from cluv.cli.disable import print_disabled_clusters
from cluv.config import get_cluv_config
from cluv.remote import Remote, control_socket_is_running
from cluv.utils import console, current_cluster

__all__ = ["login"]
logger = logging.getLogger(__name__)


async def login(
    clusters: list[str],
    disabled: dict[str, DisabledCluster] | None = None,
    prefetch_intel: bool = True,
) -> list[Remote]:
    """Create an SSH connection with the given clusters, reusing existing connections when possible.

    Parameters:
        clusters: List of cluster hostnames to connect to. If empty, will attempt to connect to all
            clusters in the config that we don't already have an active connection to.
        disabled: Optional pre-fetched mapping of disabled clusters.
        prefetch_intel: When True, prefetch light cluster intel (`sshare2`, usable GPUs,
            partition capabilities, reservations, quotas) in one batched SSH call per cluster.
    """
    disabled = disabled or get_disabled_clusters()
    print_disabled_clusters(disabled)

    clusters = list(clusters) if clusters else list(get_cluv_config().clusters_names)
    this_cluster = current_cluster()
    if this_cluster and this_cluster in clusters:
        # don't try to connect to the cluster we're already on.
        clusters.remove(this_cluster)

    # Skip disabled clusters.
    clusters = [c for c in clusters if c not in disabled]

    connections = await asyncio.gather(
        *(get_remote_without_2fa_prompt(cluster) for cluster in clusters)
    )
    if any(connections):
        console.log(
            f"Already connected to the following clusters: {[remote.hostname for remote in connections if remote]}"
        )
    else:
        console.log("No active connections to any clusters found.")

    missing_connections = [cluster for cluster, remote in zip(clusters, connections) if not remote]
    if missing_connections:
        console.log(f"Will attempt to connect to the following clusters: {missing_connections}")

    # Need to do each thing sequentially to avoid triggering multiple 2FA prompts at the same time.
    remotes: list[Remote] = []
    for cluster, remote in zip(clusters, connections):
        try:
            remotes.append(remote if remote is not None else await Remote.connect(cluster))
        except Exception as e:
            console.log(e, style="red")

    if prefetch_intel and (remotes or (this_cluster and this_cluster not in disabled)):
        from cluv.cli.intel import fetch_all_cluster_intel

        cluster_map: dict[str, Remote | None] = {r.hostname: r for r in remotes}
        if this_cluster and this_cluster not in disabled:
            cluster_map[this_cluster] = None
        intel = await fetch_all_cluster_intel(cluster_map, force=True)
        online_n = sum(1 for v in intel.values() if v.online)
        console.log(
            f"Prefetched light cluster intel (fairshare, usable GPUs, topology, maint) "
            f"for {online_n}/{len(cluster_map)} cluster(s)."
        )

    # Reconcile any finished remote jobs / stale remote $SCRATCH data now that SSH tunnels are up.
    if remotes:
        try:
            from cluv.cli.staging import reconcile_staging_ledger

            remote_map: dict[str, Remote | None] = {r.hostname: r for r in remotes}
            n_fetched, n_cleaned = await reconcile_staging_ledger(remote_map, auto_cleanup=False)
            if n_fetched or n_cleaned:
                console.log(
                    f"Reconciled remote staging ledger: fetched {n_fetched} finished run(s), "
                    f"cleaned {n_cleaned} stale remote data dir(s)."
                )
        except Exception as exc:
            logger.debug("Post-login staging reconciliation skipped: %s", exc)

    return remotes


async def get_remote_without_2fa_prompt(cluster_hostname: str) -> Remote | None:
    """Returns the Remote object for a given cluster if we already have a connection to it.

    If we don't already have a connection, this will not block for 2FA, and will return None.
    """
    if await control_socket_is_running(cluster_hostname):
        return Remote(cluster_hostname)
    return None
