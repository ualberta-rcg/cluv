"""Pure parsing functions for Slurm command output.

All functions are free of I/O and can be unit-tested against fixture strings.
"""

from __future__ import annotations

import re
import shlex
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from cluv.remote import Remote, run

FAILED_JOB_STATES = [
    "BOOT_FAIL",
    "CANCELLED",
    "DEADLINE",
    "FAILED",
    "NODE_FAIL",
    "OUT_OF_MEMORY",
    "PREEMPTED",
    "TIMEOUT",
]
# States in which a job is done for good (it won't run, or run again).
TERMINAL_JOB_STATES = [*FAILED_JOB_STATES, "COMPLETED"]


@dataclass
class StorageStats:
    """Disk usage as (used_gib, quota_gib) for $HOME and $SCRATCH."""

    home_used: float
    home_quota: float
    scratch_used: float
    scratch_quota: float


def clean_job_state(state: str) -> str:
    if "CANCELLED by" in state:
        return "CANCELLED"
    return state


def parse_timestamp(timestamp: str) -> datetime:
    return datetime.strptime(timestamp.strip(), "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)


def parse_slurm_time(time: str) -> timedelta:
    """Parse a time value from the sbatch format to a timedelta object.

    The SLURM time format (https://slurm.schedmd.com/sbatch.html#OPT_time) can be:
        1. days-hours:minutes:seconds
        2. days-hours:minutes
        3. days-hours
        4. hours:minutes:seconds
        5. minutes:seconds
        6. minutes
    """
    value = time.strip()
    if not value:
        raise ValueError(f"Could not parse time value: {time}")

    days, hours, minutes, seconds = 0, 0, 0, 0
    has_days = "-" in value
    if has_days:
        day_part, value = value.split("-", 1)
        if not day_part.isdigit():
            raise ValueError(f"Could not parse time value: {time}")
        days = int(day_part)

    parts = value.split(":")
    if len(parts) == 1:
        if not parts[0].isdigit():
            raise ValueError(f"Could not parse time value: {time}")
        if has_days:
            hours = int(parts[0])
        else:
            minutes = int(parts[0])
    elif len(parts) == 2:
        if not all(part.isdigit() for part in parts):
            raise ValueError(f"Could not parse time value: {time}")
        if has_days:
            hours = int(parts[0])
            minutes = int(parts[1])
        else:
            minutes = int(parts[0])
            seconds = int(parts[1])
    elif len(parts) == 3:
        if not all(part.isdigit() for part in parts):
            raise ValueError(f"Could not parse time value: {time}")
        hours = int(parts[0])
        minutes = int(parts[1])
        seconds = int(parts[2])
    else:
        raise ValueError(f"Could not parse time value: {time}")

    return timedelta(days=days, hours=hours, minutes=minutes, seconds=seconds)


async def get_job_states_with_sacct(remote: Remote | None, jobs: list[int]) -> list[str]:
    """Run sacct on the given job id(s) and return the output as a list of lines."""
    if not jobs:
        return []
    jobs_str = ",".join(str(job) for job in jobs)
    sacct_command = f"bash --login -c 'sacct -j {jobs_str} --format=JobID,State --parsable2 --noheader --allocations'"
    if remote:
        output = await remote.get_output(sacct_command, hide=True)
    else:
        result = await run(tuple(shlex.split(sacct_command)), hide=True)
        output = result.stdout.strip()
    # Need to unpack and assign the states to the right JobIDs, because sacct actually
    # outputs states in increasing order of Job IDs!
    job_id_to_state = parse_sacct_job_states(output)
    return [job_id_to_state[job_id] for job_id in jobs]


def parse_sacct_job_states(output: str) -> dict[int, str]:
    """Parse `job_id|state` lines from sacct into one state per job.

    A job array has one line per task (`1234_0`, `1234_[1-3]`), and a heterogeneous job (`#SBATCH
    hetjob`) one per component (`1234+0`, `1234+1`). The job is RUNNING or COMPLETED as soon as one
    of these is, else PENDING if one is pending, else the state of the first one.
    """
    states_per_job: dict[int, list[str]] = defaultdict(list)
    for line in output.splitlines():
        job_id_str, _, state = line.partition("|")
        job_id = int(re.split(r"[_+]", job_id_str, maxsplit=1)[0])
        states_per_job[job_id].append(state)
    return {
        job_id: next((s for s in ("RUNNING", "COMPLETED", "PENDING") if s in states), states[0])
        for job_id, states in states_per_job.items()
    }


async def run_sacct(
    remote: Remote | None,
    jobs: str | int,
    format: str = "State",
    additional_args: str = "",
) -> str:
    """Run sacct on the given job id, or comma-separated job ids, and return the output."""
    sacct_command = f"bash --login -c 'sacct -j {jobs} --format={format} --parsable2 --noheader --allocations {additional_args}'"
    if remote:
        return await remote.get_output(sacct_command, hide=True)
    result = await run(tuple(shlex.split(sacct_command)), hide=True)
    return result.stdout.strip()


# ---------------------------------------------------------------------------
# sinfo --noheader -N -o '%N %t %G' | sort -u | grep gpu
# ---------------------------------------------------------------------------

# Matches one GRES entry like:
#   gpu:h100:4(S:0-1)       → ('h100', '4')
#   gpu:a100:8               → ('a100', '8')
#   gpu:nvidia_h100_80gb_hbm3_3g.40gb:4(S:0-3)  → ('nvidia_h100_80gb_hbm3_3g.40gb', '4')
GRES_RE = re.compile(r"gpu:([^:(,]+):(\d+)")

# Detects a MIG profile suffix like "3g.40gb" or "1g.10gb" in a GRES model name
_MIG_PROFILE_RE = re.compile(r"(\d+)g\.\d+gb", re.IGNORECASE)

# Extracts the base model token (letters + digits) for normalization
_MODEL_TOKEN_RE = re.compile(r"([a-z]+\d+[a-z]*)", re.IGNORECASE)

# Node states that count as idle (sinfo uses mixed-case variants)
_IDLE_STATES = {"idle", "idle~", "idle+"}


def gpu_base_model(raw: str) -> str:
    """Return the base GPU model of a raw GRES name, in lowercase.

    Examples:
        >>> gpu_base_model("h100")
        'h100'
        >>> gpu_base_model("nvidia_h100_80gb_hbm3_3g.40gb")
        'h100'
        >>> gpu_base_model("a100l")
        'a100l'
    """
    # Strip optional "nvidia_" vendor prefix
    clean = re.sub(r"^nvidia_", "", raw, flags=re.IGNORECASE)
    m = _MODEL_TOKEN_RE.search(clean)
    return m.group(1).lower() if m else raw.lower()


def _normalize_gpu_model(raw: str) -> str:
    """Normalize a raw GRES GPU model name to a short human-readable form.

    MIG slices are kept as their own distinct GPU type (suffixed with their
    profile) rather than folded back into the base model, since a MIG slice
    is not interchangeable with a full physical GPU.

    Examples:
        "h100"                              → "H100"
        "a100"                              → "A100"
        "nvidia_h100_80gb_hbm3_3g.40gb"     → "H100-3g.40gb"
    """
    clean = re.sub(r"^nvidia_", "", raw, flags=re.IGNORECASE)
    base = gpu_base_model(raw).upper()

    mig = _MIG_PROFILE_RE.search(clean)
    if mig:
        return f"{base}-{mig.group(0).lower()}"
    return base


def parse_sinfo_nodes(output: str) -> dict[str, tuple[int, int]]:
    """Parse ``sinfo --noheader -N -o '%N %t %G' | sort -u | grep gpu`` output.

    Each line has the form ``<nodename> <state> <gres_field>`` where the GRES
    field may contain multiple comma-separated entries, e.g.::

        node01 idle  gpu:h100:4(S:0-1)
        rg01   alloc gpu:nvidia_h100_80gb_hbm3_3g.40gb:4(S:0-3),gpu:nvidia_h100_80gb_hbm3_1g.10gb:8(S:0-3)

    The ``sort -u`` upstream ensures each (nodename, state, gres) triple is
    unique, so nodes that belong to multiple Slurm partitions are not counted
    more than once.

    MIG slices are reported as their own GPU type (e.g. ``"H100-3g.40gb"``)
    rather than reconstructed into a physical GPU count, since a MIG slice
    can't be scheduled interchangeably with a full GPU.

    Returns:
        A dict mapping each GPU model/MIG-profile name to a ``(idle, total)``
        tuple of GRES counts, sorted by name.
    """
    per_model: dict[str, list[int]] = {}

    for line in output.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 2)
        if len(parts) < 3:
            continue
        _, state, gres_field = parts[0], parts[1].lower(), parts[2]

        matches = GRES_RE.findall(gres_field)
        if not matches:
            continue

        for raw_model, count_str in matches:
            model = _normalize_gpu_model(raw_model)
            count = int(count_str)

            idle_total = per_model.setdefault(model, [0, 0])
            idle_total[1] += count
            if state in _IDLE_STATES:
                idle_total[0] += count

    return {model: (idle, total) for model, (idle, total) in sorted(per_model.items())}


# ---------------------------------------------------------------------------
# savail (Mila-specific)
# ---------------------------------------------------------------------------

# Matches data lines like:
#   a100                 15 / 32
#   rtx8000             130 / 376
_SAVAIL_LINE_RE = re.compile(r"^(\w+)\s+(\d+)\s*/\s*(\d+)")


def parse_savail(output: str) -> dict[str, tuple[int, int]]:
    """Parse the output of the Mila-specific ``savail`` command.

    Returns:
        A dict mapping each GPU model name (e.g. ``"A100"``) to a
        ``(idle, total)`` tuple of GPU counts, sorted by model name.
    """
    per_model: dict[str, tuple[int, int]] = {}

    for line in output.splitlines():
        m = _SAVAIL_LINE_RE.match(line.strip())
        if not m:
            continue
        model, avail, total = m.group(1), int(m.group(2)), int(m.group(3))
        per_model[model.upper()] = (avail, total)

    return dict(sorted(per_model.items()))


# ---------------------------------------------------------------------------
# disk-quota (Mila-specific: lfs quota for $HOME + beegfs for $SCRATCH)
# ---------------------------------------------------------------------------

# lfs quota data line (after the "Filesystem used quota limit ..." header):
#   /home/mila  99.99G      0k    100G       -  921718 ...
# Columns: filesystem, used, soft-quota, hard-limit, ...
# We want column 1 (used) and column 3 (hard limit = effective quota).
_LFS_DATA_RE = re.compile(
    r"^\s+\S*/home\S*\s+"  # filesystem path containing "home"
    r"([\d.]+)\s*([KMGTP]i?[Bb]?)"  # used  + unit
    r"\s+\S+"  # soft quota (skip)
    r"\s+([\d.]+)\s*([KMGTP]i?[Bb]?)",  # hard limit + unit
)

# beegfs-ctl data line:
#   normandf|1471600598||   76.61 GiB|    5.00 TiB||   687792|unlimited
_BEEGFS_DATA_RE = re.compile(
    r"\w+\|\d+\|\|"
    r"\s*([\d.]+)\s*(GiB|TiB|MiB|KiB|GiB)"  # used + unit
    r"\|\s*([\d.]+)\s*(GiB|TiB|MiB|KiB|GiB)",  # hard quota + unit
)

_UNIT_TO_GIB: dict[str, float] = {
    "K": 1 / 1024**2,
    "KB": 1 / 1024**2,
    "KiB": 1 / 1024**2,
    "M": 1 / 1024,
    "MB": 1 / 1024,
    "MiB": 1 / 1024,
    "G": 1.0,
    "GB": 1.0,
    "GiB": 1.0,
    "T": 1024.0,
    "TB": 1024.0,
    "TiB": 1024.0,
    "P": 1024**2,
    "PB": 1024**2,
    "PiB": 1024**2,
}


def _to_gib(value: str, unit: str) -> float:
    return float(value) * _UNIT_TO_GIB.get(unit, 1.0)


def parse_disk_quota(output: str) -> StorageStats:
    """Parse the output of the Mila-specific ``disk-quota`` command.

    The command combines ``lfs quota`` (for $HOME) and ``beegfs-ctl``
    (for $SCRATCH) into one output. Returns values in GiB.
    """
    home_used = home_quota = scratch_used = scratch_quota = 0.0

    for line in output.splitlines():
        m = _LFS_DATA_RE.match(line)
        if m:
            home_used = _to_gib(m.group(1), m.group(2))
            home_quota = _to_gib(m.group(3), m.group(4))
            continue

        m = _BEEGFS_DATA_RE.search(line)
        if m:
            scratch_used = _to_gib(m.group(1), m.group(2))
            scratch_quota = _to_gib(m.group(3), m.group(4))

    return StorageStats(
        home_used=home_used,
        home_quota=home_quota,
        scratch_used=scratch_used,
        scratch_quota=scratch_quota,
    )


def parse_squeue_states(output: str) -> dict[str, int]:
    """Count the jobs in each state from ``squeue -h -r -o %T`` output (one state per line)."""
    counts: dict[str, int] = {}
    for line in output.splitlines():
        if state := line.strip():
            counts[state] = counts.get(state, 0) + 1
    return counts


# ---------------------------------------------------------------------------
# diskusage_report
# ---------------------------------------------------------------------------

# Matches lines like:
#   /home (user normandf)    20GiB/  25GiB    208K/ 250K
#   /scratch (user normandf) 148GiB/ 500GiB   418K/ 500K
_QUOTA_RE = re.compile(r"([\d.]+)\s*GiB\s*/\s*([\d.]+)\s*GiB")


def parse_diskusage_report(output: str) -> StorageStats:
    """Parse the output of ``diskusage_report``.

    Returns a StorageStats with values in GiB.
    Falls back to 0.0 for any filesystem not found in the output.
    """
    home_used = home_quota = scratch_used = scratch_quota = 0.0

    for line in output.splitlines():
        m = _QUOTA_RE.search(line)
        if not m:
            continue
        used, quota = float(m.group(1)), float(m.group(2))
        if "/home" in line:
            home_used, home_quota = used, quota
        elif "/scratch" in line:
            scratch_used, scratch_quota = used, quota

    return StorageStats(
        home_used=home_used,
        home_quota=home_quota,
        scratch_used=scratch_used,
        scratch_quota=scratch_quota,
    )


# ---------------------------------------------------------------------------
# dirty-cluv pure parsers: sshare2 / sshare, usable GPUs, topology, maint, --test-only
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AccountFairshare:
    """Fairshare standing for one Slurm account (from `sshare2` or `sshare -l`).

    On Alliance clusters, a `def-*` account with `RawShares == 1` is *sleeping*
    (has not run recently): submitting wakes it with its full default share and
    0 recent usage -> high priority (`waking_def=True`, NOT `sleeping=True`!).
    """

    account: str
    raw_shares: int
    percent_use: float | None  # None when RawShares <= 1 ("NA")
    scaled_levelfs: float
    account_class: str  # 'rrg' | 'aip' | 'rpp' | 'ctb' | 'def' | 'cc-debug' | 'other'
    sleeping: bool = False  # True ONLY for non-def / zero-share accounts with no real alloc
    waking_def: bool = False  # True for def-* with RawShares <= 1 (0% recent usage -> high priority!)


@dataclass(frozen=True)
class CompetingQueueBucket:
    """PII-free bucketed competing pending queue summary for Kamil's 4-metric rank.

    Stores ONLY `(partition, levelfs_bucket, job_count)` — other groups' account
    names are NEVER persisted to cache!
    """

    partition: str
    levelfs_bucket: float
    job_count: int


@dataclass(frozen=True)
class RunningPoolBucket:
    """PII-free running-job load and short-horizon freeing schedule per partition."""

    partition: str
    running_jobs: int
    running_nodes: int
    running_gpus: int
    nodes_free_1h: int
    nodes_free_3h: int
    gpus_free_1h: int
    gpus_free_3h: int
    nodes_locked_gt12h: int


@dataclass(frozen=True)
class PartitionCap:
    """Hardware & walltime capability of a partition line from `sinfo`."""

    partition: str
    max_time_sec: float | None  # None = UNLIMITED
    nodes: int
    gpu_model: str | None  # normalized base model (lowercase), e.g. 'l40s', 'h100'
    gpus_per_node: int
    cpus_per_node: int
    mem_mb_per_node: int
    shards_per_node: int = 0


_SHARD_GRES_RE = re.compile(r"shard:([^:(,]+):(\d+)", re.IGNORECASE)


def valid_softmig_denominators(gpus_per_node: int, shards_per_node: int) -> list[int]:
    """Return valid Soft-MIG denominators (>1) dividing `shards_per_node // gpus_per_node`.

    Per the Alliance Slurm spec: `shard:l40s:16` on 4 GPUs -> 4 shards/GPU ->
    valid denominators `[2, 4]` (`--gres=gpu:l40s.2:1` or `gpu:l40s.4:1`; `.1` is rejected).
    """
    if gpus_per_node <= 0 or shards_per_node <= 0:
        return []
    spg = shards_per_node // gpus_per_node
    if spg <= 1:
        return []
    return [d for d in range(2, spg + 1) if spg % d == 0]


@dataclass(frozen=True)
class ReservationInfo:
    """Active or upcoming Slurm reservation from `sinfo -T`."""

    name: str
    start_utc: datetime | None
    end_utc: datetime | None
    state: str
    nodes: int
    is_maint: bool


@dataclass(frozen=True)
class TestOnlyResult:
    """Parsed result of `TZ=UTC sbatch --test-only`."""

    ok: bool
    est_start_utc: datetime | None = None
    est_wait_sec: float | None = None
    routed_partition: str | None = None
    error: str | None = None


def classify_account(account: str) -> str:
    """Classify an Alliance/HPC account name by prefix."""
    a = account.strip().lower()
    if a.startswith("cc-debug"):
        return "cc-debug"
    prefix = a.split("-", 1)[0]
    if prefix in ("rrg", "aip", "rpp", "ctb", "def"):
        return prefix
    return "other"


def parse_sshare2(output: str) -> dict[str, AccountFairshare]:
    """Parse `sshare2 -n` (or full `sshare2`) output into account -> AccountFairshare.

    Expected columns:
        Account   RawShares   RecentUsage   PercentUse   Scaled_LevelFS
    """
    result: dict[str, AccountFairshare] = {}
    for line in output.splitlines():
        s = line.strip()
        if not s or s.startswith(("Account", "-", "=", "EN:", "FR:", "http")):
            continue
        parts = s.split()
        if len(parts) < 5:
            continue
        acct, raw_s, _recent_s, pct_s, lfs_s = parts[:5]
        try:
            raw_shares = int(float(raw_s))
            scaled_lfs = float(lfs_s)
        except ValueError:
            continue
        pct_use: float | None = None
        if pct_s.upper() != "NA":
            try:
                pct_use = float(pct_s.rstrip("%"))
            except ValueError:
                pct_use = None
        acct_cls = classify_account(acct)
        waking_def = (acct_cls == "def" and raw_shares <= 1)
        sleeping = (raw_shares <= 0) or (acct_cls != "def" and raw_shares <= 1)
        result[acct] = AccountFairshare(
            account=acct,
            raw_shares=raw_shares,
            percent_use=pct_use,
            scaled_levelfs=min(scaled_lfs, 1e4) if scaled_lfs == scaled_lfs else 0.0,
            account_class=acct_cls,
            sleeping=sleeping,
            waking_def=waking_def,
        )
    return result


def parse_sshare_fallback(output: str) -> dict[str, AccountFairshare]:
    """Parse `sshare -l --parsable2 --noheader -o Account,User,RawShares,NormShares,RawUsage,NormUsage,LevelFS`.

    Keeps ONLY account-level rows (`User == ""`) and ignores `root`.
    """
    result: dict[str, AccountFairshare] = {}
    for line in output.splitlines():
        parts = line.split("|")
        if len(parts) < 7:
            continue
        acct = parts[0].strip()
        user = parts[1].strip()
        if not acct or acct == "root" or user != "":
            continue
        try:
            raw_shares = int(float(parts[2].strip() or "0"))
        except ValueError:
            raw_shares = 0
        try:
            norm_shares = float(parts[3].strip() or "0")
            norm_usage = float(parts[5].strip() or "0")
        except ValueError:
            norm_shares = norm_usage = 0.0
        lfs_raw = parts[6].strip().lower()
        if lfs_raw == "inf":
            lfs = 1e4
        else:
            try:
                lfs = min(float(lfs_raw), 1e4) if lfs_raw else 0.0
            except ValueError:
                lfs = 0.0
        pct = (norm_usage / norm_shares * 100.0) if norm_shares > 0 else None
        acct_cls = classify_account(acct)
        waking_def = (acct_cls == "def" and raw_shares <= 1)
        sleeping = (raw_shares <= 0) or (acct_cls != "def" and raw_shares <= 1)
        result[acct] = AccountFairshare(
            account=acct,
            raw_shares=raw_shares,
            percent_use=pct,
            scaled_levelfs=lfs,
            account_class=acct_cls,
            sleeping=sleeping,
            waking_def=waking_def,
        )
    return result


def parse_usable_gpus(text: str) -> dict[str, int]:
    """Parse usable GPUs from either a MOTD cluster file (`gpu_usable=N`) or `scontrol -o show nodes`.

    Uses the vulcan-status heuristic on `scontrol -o show nodes`: a free GPU is
    only usable if its node also has the GPU-proportional share of free CPU and RAM.
    Returns mapping of lowercase base GPU model (or `'gpu'` for MOTD totals) -> usable count.
    """
    if not text or not text.strip():
        return {}
    if "gpu_usable=" in text:
        for line in text.splitlines():
            if line.strip().startswith("gpu_usable="):
                try:
                    return {"gpu": max(int(float(line.split("=", 1)[1].strip())), 0)}
                except ValueError:
                    return {}

    usable_by_model: dict[str, int] = defaultdict(int)
    for line in text.splitlines():
        if "CfgTRES=" not in line:
            continue
        m_state = re.search(r"\bState=(\S+)", line)
        if m_state and any(
            bad in m_state.group(1).upper() for bad in ("DOWN", "DRAIN", "FAIL", "MAINT", "UNK")
        ):
            continue
        cfg_gpus = alloc_gpus = cfg_cpus = alloc_cpus = real_mem = alloc_mem = 0.0
        gpu_model = "gpu"
        for tok in line.split():
            if tok.startswith("CfgTRES="):
                m_g = re.search(r"gres/gpu:([^=,]+)=(\d+)", tok)
                if m_g:
                    gpu_model = gpu_base_model(m_g.group(1))
                    cfg_gpus = float(m_g.group(2))
                else:
                    m_g2 = re.search(r"gres/gpu=(\d+)", tok)
                    if m_g2:
                        cfg_gpus = float(m_g2.group(1))
                m_c = re.search(r"cpu=(\d+)", tok)
                if m_c:
                    cfg_cpus = float(m_c.group(1))
            elif tok.startswith("AllocTRES="):
                m_g = re.search(r"gres/gpu=(\d+)", tok)
                if m_g:
                    alloc_gpus = float(m_g.group(1))
                else:
                    m_g2 = re.search(r"gres/gpu:[^=,]+=(\d+)", tok)
                    if m_g2:
                        alloc_gpus = float(m_g2.group(1))
                m_c = re.search(r"cpu=(\d+)", tok)
                if m_c:
                    alloc_cpus = float(m_c.group(1))
            elif tok.startswith("RealMemory="):
                try:
                    real_mem = float(tok.split("=", 1)[1])
                except ValueError:
                    pass
            elif tok.startswith("AllocMem="):
                try:
                    alloc_mem = float(tok.split("=", 1)[1])
                except ValueError:
                    pass
        if cfg_gpus <= 0:
            continue
        cpu_per = cfg_cpus / cfg_gpus
        mem_per = real_mem / cfg_gpus if real_mem > 0 else 0.0
        free = int(cfg_gpus - alloc_gpus)
        by_cpu = int((cfg_cpus - alloc_cpus) / cpu_per) if cpu_per > 0 else free
        by_mem = int((real_mem - alloc_mem) / mem_per) if mem_per > 0 else free
        u = max(min(free, by_cpu, by_mem), 0)
        usable_by_model[gpu_model] += u
    return dict(usable_by_model)


def parse_partition_topology(output: str) -> list[PartitionCap]:
    """Parse `sinfo -h -o "%P|%l|%D|%G|%c|%m"` into PartitionCap entries."""
    caps: list[PartitionCap] = []
    for line in output.splitlines():
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 4:
            continue
        pname = parts[0].rstrip("*")
        tl_raw = parts[1]
        max_time_sec: float | None
        if tl_raw.lower() in ("infinite", "unlimited"):
            max_time_sec = None
        else:
            try:
                max_time_sec = parse_slurm_time(tl_raw).total_seconds()
            except ValueError:
                max_time_sec = None
        try:
            nodes = int(parts[2])
        except ValueError:
            nodes = 0
        gres_raw = parts[3]
        gpu_model: str | None = None
        gpus_per_node = 0
        shards_per_node = 0
        m_g = GRES_RE.search(gres_raw)
        if m_g:
            gpu_model = gpu_base_model(m_g.group(1))
            gpus_per_node = int(m_g.group(2))
        m_sh = _SHARD_GRES_RE.search(gres_raw)
        if m_sh:
            shards_per_node = int(m_sh.group(2))
        cpus_per_node = 0
        mem_mb_per_node = 0
        if len(parts) >= 5:
            m_c = re.match(r"(\d+)", parts[4])
            if m_c:
                cpus_per_node = int(m_c.group(1))
        if len(parts) >= 6:
            m_m = re.match(r"(\d+)", parts[5])
            if m_m:
                mem_mb_per_node = int(m_m.group(1))
        caps.append(
            PartitionCap(
                partition=pname,
                max_time_sec=max_time_sec,
                nodes=nodes,
                gpu_model=gpu_model,
                gpus_per_node=gpus_per_node,
                cpus_per_node=cpus_per_node,
                mem_mb_per_node=mem_mb_per_node,
                shards_per_node=shards_per_node,
            )
        )
    return caps


def parse_reservations(output: str) -> list[ReservationInfo]:
    """Parse `sinfo -T -h -o "%n|%S|%E|%T|%D|%N"` into ReservationInfo records."""
    resv: list[ReservationInfo] = []
    for line in output.splitlines():
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 5:
            continue
        name, start_s, end_s, state, nodes_s = parts[:5]
        if not name or name.lower() == "reservation":
            continue
        start_utc: datetime | None = None
        end_utc: datetime | None = None
        for s_val, is_end in ((start_s, False), (end_s, True)):
            if s_val and s_val not in ("Unknown", "N/A", "None"):
                try:
                    dt = parse_timestamp(s_val)
                    if is_end:
                        end_utc = dt
                    else:
                        start_utc = dt
                except ValueError:
                    pass
        try:
            nodes = int(nodes_s)
        except ValueError:
            nodes = 0
        is_maint = ("maint" in name.lower()) or ("MAINT" in state.upper())
        resv.append(
            ReservationInfo(
                name=name,
                start_utc=start_utc,
                end_utc=end_utc,
                state=state,
                nodes=nodes,
                is_maint=is_maint,
            )
        )
    return resv


_TEST_ONLY_START_RE = re.compile(r"start at (\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})")
_TEST_ONLY_PART_RE = re.compile(r"(?:in partition|being changed to)\s+([\w-]+)")


def parse_test_only_output(
    output: str, returncode: int, now_utc: datetime | None = None
) -> TestOnlyResult:
    """Parse combined stdout+stderr of `TZ=UTC sbatch --test-only`."""
    now = now_utc or datetime.now(tz=timezone.utc)
    m_part = _TEST_ONLY_PART_RE.search(output)
    routed = m_part.group(1) if m_part else None

    if returncode != 0:
        clean = re.sub(r"\x1b\[[0-9;]*m", "", output)
        err_lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
        err = next(
            (ln for ln in err_lines if "error" in ln.lower()),
            err_lines[-1] if err_lines else "sbatch --test-only failed",
        )
        return TestOnlyResult(ok=False, routed_partition=routed, error=err)

    m_start = _TEST_ONLY_START_RE.search(output)
    if not m_start:
        return TestOnlyResult(ok=True, routed_partition=routed)

    est_dt = parse_timestamp(m_start.group(1))
    wait_sec = max((est_dt - now).total_seconds(), 0.0)
    return TestOnlyResult(
        ok=True,
        est_start_utc=est_dt,
        est_wait_sec=wait_sec,
        routed_partition=routed,
    )


# Log-spaced LevelFS buckets (strictly PII-free: account names discarded immediately)
_LEVELFS_BINS = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0, 1000.0)


def _quantize_levelfs(val: float) -> float:
    for edge in _LEVELFS_BINS:
        if val <= edge:
            return edge
    return _LEVELFS_BINS[-1]


def _account_resource_suffix(account: str) -> str:
    """Return '_gpu', '_cpu', or '' for an account name."""
    a = account.strip().lower()
    if a.endswith("_gpu"):
        return "_gpu"
    if a.endswith("_cpu"):
        return "_cpu"
    return ""


def infer_active_default_shares(
    all_accounts: dict[str, AccountFairshare],
) -> dict[str, int]:
    """Find the active `RawShares` of non-sleeping `def-*` accounts per suffix ('_gpu', '_cpu', '').

    Per Alliance scheduling policy: a sleeping `def-*` account (`RawShares == 1`)
    is immediately assigned the active default share upon job submission, scaling
    its `LevelFS` proportionally (`levelfs * active_def_share`).
    """
    by_suffix: dict[str, list[int]] = defaultdict(list)
    for acct, fs in all_accounts.items():
        if fs.account_class == "def" and fs.raw_shares > 1:
            by_suffix[_account_resource_suffix(acct)].append(fs.raw_shares)
    out: dict[str, int] = {}
    for suf, vals in by_suffix.items():
        vals.sort()
        out[suf] = vals[len(vals) // 2]  # median active default share
    return out


def apply_waking_default_shares(
    fairshare: dict[str, AccountFairshare],
    active_def_shares: dict[str, int],
) -> dict[str, AccountFairshare]:
    """Recompute `scaled_levelfs`, `percent_use`, and `raw_shares` for waking `def-*` accounts.

    Uses the active default share for the same resource suffix (`_gpu` / `_cpu` / `''`):
      - `sshare2` computes `scaled_levelfs = raw_shares / recent_usage` (with `raw_shares == 1`
        while sleeping), so waking with `active_share` multiplies `scaled_levelfs` by
        `active_share` and yields `percent_use = 100 / woken_levelfs`.
    """
    if not active_def_shares:
        return fairshare
    updated: dict[str, AccountFairshare] = {}
    for acct, fs in fairshare.items():
        if fs.waking_def:
            suf = _account_resource_suffix(acct)
            active_share = active_def_shares.get(suf) or active_def_shares.get("")
            if active_share and active_share > 1:
                base_lfs = fs.scaled_levelfs if fs.scaled_levelfs > 0 else 1e4
                woken_lfs = min(base_lfs * active_share, 1e4)
                woken_pct = (100.0 / woken_lfs) if woken_lfs > 0 else None
                updated[acct] = AccountFairshare(
                    account=fs.account,
                    raw_shares=active_share,
                    percent_use=round(woken_pct, 2) if woken_pct is not None else None,
                    scaled_levelfs=woken_lfs,
                    account_class=fs.account_class,
                    sleeping=False,
                    waking_def=True,
                )
                continue
        updated[acct] = fs
    return updated


def parse_competing_queue(
    squeue_pd_output: str,
    account_levelfs: dict[str, AccountFairshare],
) -> list[CompetingQueueBucket]:
    """Aggregate `squeue -h -t PD -o "%P|%a"` + account LevelFS into PII-free buckets.

    No usernames or other groups' account names are retained in the output.
    """
    counts: dict[tuple[str, float], int] = defaultdict(int)
    for line in squeue_pd_output.splitlines():
        if "|" not in line:
            continue
        part_raw, _, acct_raw = line.partition("|")
        acct = acct_raw.strip()
        parts = [p.strip().rstrip("*") for p in part_raw.split(",") if p.strip()]
        if not parts:
            continue
        fs = account_levelfs.get(acct)
        if fs is None:
            lfs = 1.0
        elif fs.waking_def and fs.raw_shares <= 1:
            lfs = 10.0
        else:
            lfs = fs.scaled_levelfs
        bucket = _quantize_levelfs(lfs)
        # Count under primary partition (first listed) to avoid double-counting multi-partition specs
        counts[(parts[0], bucket)] += 1
    return [
        CompetingQueueBucket(partition=p, levelfs_bucket=b, job_count=c)
        for (p, b), c in sorted(counts.items())
    ]


def parse_running_turnover(squeue_r_output: str) -> list[RunningPoolBucket]:
    """Aggregate `squeue -h -t R -o "%P|%L|%D|%b"` into per-partition running load & freeing rates.

    Zero usernames or job names. Tolerates special TimeLeft tokens ('UNLIMITED', 'INVALID', etc.).
    """
    agg: dict[str, list[int]] = {}
    for line in squeue_r_output.splitlines():
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 3:
            continue
        part = parts[0].split(",", 1)[0].strip().rstrip("*")
        if not part:
            continue
        tl_s = parts[1]
        try:
            rem_sec = parse_slurm_time(tl_s).total_seconds()
        except ValueError:
            rem_sec = 12 * 3600.0  # unknown/UNLIMITED -> treat as long-running
        try:
            nodes = max(int(parts[2]), 1)
        except ValueError:
            nodes = 1
        gres_s = parts[3] if len(parts) >= 4 else ""
        gpus = 0
        for m in GRES_RE.finditer(gres_s):
            gpus += int(m.group(2))
        if gpus == 0:
            m_bare = re.search(r"gpu:(\d+)", gres_s, re.IGNORECASE)
            if m_bare:
                gpus = int(m_bare.group(1))
        total_gpus = gpus * nodes if gpus > 0 else 0

        acc = agg.setdefault(part, [0, 0, 0, 0, 0, 0, 0, 0])
        acc[0] += 1  # running_jobs
        acc[1] += nodes
        acc[2] += total_gpus
        if rem_sec <= 3600.0:
            acc[3] += nodes
            acc[5] += total_gpus
        if rem_sec <= 3 * 3600.0:
            acc[4] += nodes
            acc[6] += total_gpus
        if rem_sec > 12 * 3600.0:
            acc[7] += nodes

    return [
        RunningPoolBucket(
            partition=p,
            running_jobs=v[0],
            running_nodes=v[1],
            running_gpus=v[2],
            nodes_free_1h=v[3],
            nodes_free_3h=v[4],
            gpus_free_1h=v[5],
            gpus_free_3h=v[6],
            nodes_locked_gt12h=v[7],
        )
        for p, v in sorted(agg.items())
    ]
