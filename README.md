# dirty-cluv (`ualberta-rcg/cluv`, branch `dirty-cluv`)

> **Fork attribution:** This repository is a fork of [**`mila-iqia/cluv`**](https://github.com/mila-iqia/cluv) (created by Fabrice Normandin and contributors at Mila). All core SSH multiplexing, `uv` syncing, Slurm parsers, Hydra launcher, and documentation belong to the upstream `cluv` authors (upstream docs: https://mila-iqia.github.io/cluv/).

---

## Why `dirty-cluv`?

Upstream `cluv submit first` races identical jobs across every connected cluster, every configured allocation, and every `--vram` GPU type, then calls `scancel` on all losers. At scale, that mass-submit-and-cancel pattern inflates queues, distorts backfill and accounting, and replicates data to clusters that never run the job.

**`dirty-cluv`** keeps all of `cluv`'s per-cluster customization (`[tool.cluv.clusters.<name>]`) while replacing mass-racing with an **elimination-first, single-submission, storage-aware** workflow:

1. **Light, non-harmful cluster intel on `login` / `status` / `submit`** (15-min TTL cache, Privacy-Mode safe, zero user enumeration):
   - `sshare2` (fallback `sshare -l` without `-a`) → `Scaled_LevelFS`, `%Use`, `RawShares`, account class (`rrg`/`aip` vs `def`, detects `RawShares <= 1` sleeping accounts)
   - Usable GPUs (local MOTD summary if present, else `scontrol` CPU+RAM+GPU heuristic)
   - Partition hardware & walltime capabilities (`sinfo`)
   - Active/upcoming **maintenance reservations** (`sinfo -T`)
   - Own queue footprint (`squeue -u $USER`) & storage quotas (`diskusage_report` / `disk-quota`)
2. **Eliminate bad clusters first, rank only the survivors (`submit best` / `submit first`):**
   - Rules out offline clusters, maintenance overlaps, missing GPU/CPU/RAM/walltime capacity, sleeping accounts, and low `$SCRATCH` quota — printing a transparent decision table showing *why* every skipped cluster was eliminated.
   - Deduplicates within each cluster (picks ONE best account/GPU type, preferring healthy `rrg`/`aip` over `def-`).
   - Runs a bounded `TZ=UTC sbatch --test-only` sanity check on **only the top 3 survivors** (catches Slurm rejections; gentle clamped tie-breaker, never raw `argmin`).
   - Optional **LLM `--advisor`** (configured via `CLUV_ADVISOR_URL` / `CLUV_ADVISOR_API_KEY` / `CLUV_ADVISOR_MODEL`; zero hardcoded hostnames/keys) with automatic deterministic fallback.
   - Syncs and submits **ONCE** to the single winner, stamping `--comment="dirty-cluv:..."`, with automatic fallback to candidate #2 on sync/submit failure — **zero `scancel`**.
   - Legacy racing is **disabled by default** and gated behind explicit `--race` (hard-capped at `--max-race`, max 3).
3. **Home-cluster locality & crash-safe diff-rsync (`--data-dir` / `home_cluster`):**
   - When the winner is `home_cluster`, **zero data copy** happens (`CLUV_DATA_DIR` points locally).
   - When running remotely, only the diff is `rsync`'d over the existing SSH ControlMaster tunnel to the winner, tracked in a crash-safe `RemoteStagingRecord` ledger (aware of shared-filesystem sibling clusters like `trillium`/`trillium-gpu`) so finished remote outputs are fetched back first and stale remote `$SCRATCH` copies can be reaped cleanly via `dirty-cluv clean --remote-data`.
4. **Clean `ClusterScorer` plug-in hook** (`cluv/cli/selector.py`) ready to consume per-cluster wait-time predictors (e.g. `ualberta-rcg/slurm-queue-time-pred`) without changing `submit.py`.

---

## Quick Usage

```bash
# Log in to configured clusters and prefetch light cluster intel
dirty-cluv login

# See clusters with FairShare (Scaled_LevelFS), Usable GPUs, maint warnings, and staged data
dirty-cluv status

# Inspect cluster elimination + ranking without submitting
dirty-cluv submit best --dry-run scripts/job.sh --gpus=1 --time=4:00:00

# Polite single-shot submit (with optional data dir on home_cluster & optional LLM advisor)
dirty-cluv submit best --data-dir ./my_data --advisor scripts/job.sh --gpus=1 --time=4:00:00

# Fetch finished remote runs from the staging ledger & reap stale remote $SCRATCH copies
dirty-cluv clean --remote-data
```

Both `dirty-cluv` and `cluv` console scripts are provided. All existing `[tool.cluv]` options and Hydra launcher (`hydra_plugins/cluv/`) workflows remain compatible.
