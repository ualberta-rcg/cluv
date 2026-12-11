"""Lightweight config system based on a section in the pyproject.toml file."""

from __future__ import annotations

import dataclasses
import functools
import logging
import os
import tomllib
from dataclasses import field
from pathlib import Path, PurePath, PurePosixPath
from typing import Generic

from pydantic import BaseModel, ConfigDict
from pydantic.dataclasses import dataclass
from typing_extensions import TypeVar

from cluv.sbatch_args import SbatchArgs
from cluv.utils import current_cluster, find_pyproject

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PartialClusterConfig:
    """Per-cluster configuration options."""

    env: dict[str, str] = field(default_factory=dict)
    """Environment variables to set when running Slurm commands on this cluster."""

    sbatch_args: SbatchArgs | list[SbatchArgs] = field(default_factory=dict)
    """Per-cluster sbatch flags, overriding the global `sbatch_args`.

    A list of flag sets can be used when you have access to more than one allocation on this
    cluster (for example a `def-` and an `rrg-` account). `cluv submit <cluster>` then submits one
    job per allocation and keeps the first one that starts, cancelling the others.
    """

    results_path: str | None = None
    """Path to the results directory for a specific cluster."""

    datasets_path: str | None = None
    """Different path where the datasets should be replicated on this cluster.

    When `None`, this defaults to the top-level config's `datasets_path`.

    This folder will be synced from the current cluster to all other clusters at their respective `dataset_path`.
    """

    job_script_path: str | None = None
    """Path to the job script to use by default on this cluster."""

    project_dir: str | None = None
    """Path where the project should be cloned on this cluster."""

    cluster_link: str | None = None
    """Link to the documentation of this cluster (how to get access, how to use it, ...)."""

    whole_node_only: bool | None = None
    """True on clusters that only allocate whole nodes (e.g. Trillium). None uses built-in defaults."""

    offline_compute: bool = True
    """True when compute nodes lack direct internet (uv sync & staging must happen on login nodes)."""

    home_on_compute: bool | None = None
    """False on clusters where $HOME is not mounted/writable on compute nodes (e.g. Trillium, Killarney)."""


# Built-in defaults for well-known Alliance cluster policies (overridable per cluster in pyproject.toml).
# Verified via Alliance docs: Trillium CPU requires full 192-core nodes, while Trillium-GPU allows 1/4-node (1 GPU) jobs.
DEFAULT_WHOLE_NODE_CLUSTERS = frozenset({"trillium"})
DEFAULT_NO_HOME_ON_COMPUTE_CLUSTERS = frozenset({"trillium", "trillium-gpu", "killarney"})


PathType = TypeVar("PathType", Path, PurePosixPath, default=PurePosixPath)


@dataclass(frozen=True)
class ClusterConfig(Generic[PathType]):
    """Per-cluster configuration options.

    The path fields in this class are by default 'pure' posix paths, to make it explicit that they
    can't be used on the local filesystem, and to avoid errors like trying to call .open/.mkdir/etc.
    On the current cluster, when calling `current_cluster_config`, they are actual `Path`s.
    """

    env: dict[str, str]
    """Environment variables to set when running Slurm commands on this cluster."""

    sbatch_args: list[SbatchArgs]
    """Merged sbatch flags (global defaults overridden by per-cluster values).

    There is one entry per allocation configured for this cluster, and always at least one.
    """

    results_path: PathType
    """Path to the results directory for a specific cluster."""

    datasets_path: PathType | None
    """Different path where the datasets should be replicated on this cluster.

    When `None`, this defaults to the top-level config's `datasets_path`.

    This folder will be synced from the current cluster to all other clusters at their respective `dataset_path`.
    """

    job_script_path: PathType | None
    """Path to the job script to use by default on this cluster."""

    project_dir: PathType | None
    """Path where the project should be cloned on this cluster."""

    cluster_link: str | None
    """Link to the documentation of this cluster (how to get access, how to use it, ...)."""

    whole_node_only: bool = False
    offline_compute: bool = True
    home_on_compute: bool = True


@dataclass(frozen=True)
class SelectionConfig:
    """Weights and thresholds for dirty-cluv's elimination-first polite cluster selector."""

    intel_ttl_minutes: int = 15
    """How long cached cluster intel (fairshare, usable GPUs, quotas, maint) stays fresh."""

    min_levelfs_soft_floor: float = 0.05
    """Soft-eliminate clusters whose Scaled_LevelFS falls below this floor when better clusters exist."""

    test_only_top_k: int = 3
    """Maximum number of surviving clusters probed with `sbatch --test-only`."""

    test_only_timeout_seconds: float = 15.0
    """Per-cluster timeout for `sbatch --test-only` sanity checks."""

    scratch_safety_multiplier: float = 2.0
    """Require remote free $SCRATCH >= multiplier * data_dir_size + scratch_safety_gib."""

    scratch_safety_gib: float = 5.0
    """Minimum free $SCRATCH headroom (GiB) required on a target cluster."""

    max_fallbacks: int = 2
    """How many runner-up clusters to try if sync or sbatch fails on the #1 choice."""

    max_race: int = 2
    """Default cap on simultaneous submissions when legacy `--race` is explicitly requested."""

    max_cluster_fraction_soft: float = 0.20
    """Soft-eliminate small clusters where this job alone would consume >20% of eligible nodes/GPUs."""


@dataclass(frozen=True)
class LocalConfig:
    """Config for using cluv on a local machine (not on a Slurm cluster)."""

    env: dict[str, str] = field(default_factory=dict)
    """Environment variables to set when using cluv on a local machine (not on a Slurm cluster).
    For example, this can be used to set a fake "$SCRATCH" directory to use when not on a Slurm cluster.
    """


class CluvConfig(BaseModel):
    """Configuration options for Cluv, loaded from the pyproject.toml file."""

    # Pydantic Model configuration.
    model_config = ConfigDict(
        extra="forbid",  # throw an error if extra fields are provided
        validate_default=True,  # validate default values
        use_attribute_docstrings=True,  # for field descriptions
        revalidate_instances="always",
    )

    env: dict[str, str] = {}
    """Global environment variables set on all clusters when running Slurm commands."""

    sbatch_args: SbatchArgs = {}
    """Global sbatch flags applied on all clusters.

    These are passed directly to `sbatch` and complement `env` (which sets `SBATCH_*` env vars).
    See `[tool.cluv.clusters.<name>.sbatch_args]` for per-cluster overrides.
    """

    results_path: str
    """Default path to the results directory for all clusters (may contain env vars like $SCRATCH)."""

    results_symlink: str = "logs"
    """Name of the symlink created in the project directory pointing to `results_path`."""

    data_source: str | None = None
    """`hostname:/path` or `/local/path` of where to get the data from.

    When set to `hostname:/path`, Cluv pulls the dataset from the given remote cluster before
    pushing it to all target clusters.
    When set to a plain path (no `hostname:` prefix), the data is read directly from that local
    path and pushed to each target cluster without a prior pull step.
    """

    datasets_path: str | None = None
    """Path to a dataset directory, for example, `'$SCRATCH/my_dataset'`

    This folder will be synced from the current cluster to all other clusters at their respective `dataset_path`.
    """

    job_script_path: str | None = None
    """Default path to the job script to submit when one is not passed explicitly to `cluv submit`.

    This can be overridden for specific clusters in the `clusters` section, and can also be
    overridden on the fly by passing a different job script to `cluv submit`.
    """

    project_dir: str | None = None
    """Default path where the project should be cloned on clusters."""

    clusters: dict[str, PartialClusterConfig] = {}
    """Configuration options for each cluster.

    The keys are cluster names, and values are configs that override options for that cluster.
    """

    local: LocalConfig = LocalConfig()

    # --- dirty-cluv additions (all optional, backwards-compatible) ---
    home_cluster: str | None = None
    """Home cluster where canonical data and results live (auto-detected via current_cluster() if unset)."""

    data_dir: str | None = None
    """Canonical data directory on `home_cluster` (staged via diff-rsync only when running remotely)."""

    remote_data_path: str | None = None
    """Remote staging destination for `data_dir` (defaults to `$SCRATCH/cluv-data/<project>`)."""

    setup_via_job: bool = False
    """Run remote `uv sync` / env setup inside a tiny 1-CPU Slurm job instead of on the login node."""

    cleanup_remote_data_days: int = 7
    """Days after which fetched remote staged data is flagged/reaped as stale."""

    advisor: bool = False
    """Enable optional LLM advisor (configured via CLUV_ADVISOR_URL) by default on `submit`."""

    selection: SelectionConfig = SelectionConfig()

    @property
    def clusters_names(self) -> list[str]:
        return list(self.clusters.keys())

    @property
    def data_source_cluster(self) -> str | None:
        """The cluster in `data_source`, or None if `data_source` is unset or a local path."""
        if self.data_source and ":" in self.data_source:  # "[cluster:]path" (POSIX-only tool)
            return self.data_source.partition(":")[0]
        return None

    @property
    def data_source_path(self) -> str | None:
        """The path in `data_source`, without the cluster, or None if `data_source` is unset."""
        if self.data_source and ":" in self.data_source:
            return self.data_source.partition(":")[2]
        return self.data_source

    def get_cluster_config(self, cluster: str) -> ClusterConfig:
        """Returns the cluster config for a specific cluster.

        The environment variables as part of paths will *not* be resolved.
        """
        cluster_config = self.clusters.get(cluster)
        if cluster_config is None:
            raise KeyError(
                f"Cluster {cluster!r} is not configured. Available: {self.clusters_names}"
            )
        results_path = cluster_config.results_path or self.results_path
        datasets_path = cluster_config.datasets_path or self.datasets_path
        job_script_path = cluster_config.job_script_path or self.job_script_path
        project_dir = cluster_config.project_dir or self.project_dir
        # One set of sbatch args per allocation on this cluster (a single one in most cases).
        sbatch_args_list = cluster_config.sbatch_args
        if isinstance(sbatch_args_list, dict):
            sbatch_args_list = [sbatch_args_list]

        whole_node_only = (
            cluster_config.whole_node_only
            if cluster_config.whole_node_only is not None
            else (cluster.lower() in DEFAULT_WHOLE_NODE_CLUSTERS)
        )
        home_on_compute = (
            cluster_config.home_on_compute
            if cluster_config.home_on_compute is not None
            else (cluster.lower() not in DEFAULT_NO_HOME_ON_COMPUTE_CLUSTERS)
        )

        return ClusterConfig(
            env=self.env | cluster_config.env,
            sbatch_args=[self.sbatch_args | sbatch_args for sbatch_args in sbatch_args_list]
            or [dict(self.sbatch_args)],
            results_path=PurePosixPath(results_path),
            datasets_path=PurePosixPath(datasets_path) if datasets_path else None,
            job_script_path=PurePosixPath(job_script_path) if job_script_path else None,
            project_dir=PurePosixPath(project_dir) if project_dir else None,
            cluster_link=cluster_config.cluster_link,
            whole_node_only=whole_node_only,
            offline_compute=cluster_config.offline_compute,
            home_on_compute=home_on_compute,
        )


@functools.cache
def get_cluv_config() -> CluvConfig:
    """Get the cluv config, loading it from the pyproject.toml if needed."""
    return load_cluv_config(find_pyproject())


def has_cluv_config(pyproject_path: Path) -> bool:
    """Check if the pyproject.toml contains a cluv config"""
    with pyproject_path.open("rb") as handle:
        data = tomllib.load(handle)
    return "cluv" in data.get("tool", {})


def set_local_env_vars(env_vars: dict[str, str]) -> None:
    for key, value in env_vars.items():
        while "$" in value:
            new_value = os.path.expandvars(value)
            if new_value == value:
                break
            value = new_value
        if key in os.environ:
            logger.warning(
                f"Overwriting local env var {key}={os.environ[key]} "
                rf"with value from \[tool.cluv.local.env] {value}"
            )
        else:
            logger.info(rf"Setting local env var {key}={value} from \[tool.cluv.local.env]")
        os.environ[key] = value


def load_cluv_config(pyproject_path: Path) -> CluvConfig:
    with pyproject_path.open("rb") as handle:
        data = tomllib.load(handle)

    cluv: dict = data.get("tool", {}).get("cluv", {})
    if not cluv:
        raise RuntimeError(f"No cluv config in {pyproject_path} file.")

    if current_cluster() is None:
        set_local_env_vars(cluv.get("local", {}).get("env", {}))
    config = CluvConfig.model_validate(cluv, extra="forbid")
    return config


def current_cluster_config() -> ClusterConfig[Path] | None:
    """Returns the `ClusterConfig` of the current cluster, or None if not currently on a cluster."""
    cluster = current_cluster()
    if not cluster:
        return None  # not on a cluster.
    cluv_config = get_cluv_config()
    cluster_config = cluv_config.get_cluster_config(cluster)
    if cluster == cluv_config.data_source_cluster and (data_path := cluv_config.data_source_path):
        # use the dataset path from the data_source setting as the datasets_path.
        cluster_config = dataclasses.replace(cluster_config, datasets_path=Path(data_path))
    return dataclasses.replace(  # type: ignore
        cluster_config,
        **{
            f.name: Path(os.path.expandvars(v))
            for f in dataclasses.fields(cluster_config)
            if isinstance(v := getattr(cluster_config, f.name), PurePath)
        },
    )
