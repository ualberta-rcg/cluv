# CLAUDE.md — `dirty-cluv` (`ualberta-rcg/cluv`)

Fork of [`mila-iqia/cluv`](https://github.com/mila-iqia/cluv) (upstream author: Fabrice Normandin, Mila). Always preserve upstream attribution.

## Hard Rules (Public Repo)

- **No PII or user enumeration**: never run `sshare -a` or `squeue` for other users' usernames. Only query the invoking user's own accounts (`sshare2` / `sshare -l` without `-a`), own jobs (`squeue -u $USER`), and public cluster state (`sinfo`, `sinfo -T`, `scontrol -o show nodes`).
- **No hardcoded hostnames, API keys, or personal accounts**: LLM advisor config comes exclusively from env vars (`CLUV_ADVISOR_URL`, `CLUV_ADVISOR_API_KEY`, `CLUV_ADVISOR_MODEL`).
- **Default is single-submit (zero `scancel`)**: never re-enable mass-cluster racing by default. Legacy `--race` remains explicit opt-in and hard-capped at max 3.
- **Hydra compatibility**: preserve `submit()` default arguments, `_skip_sync=True`, `display_commands` ContextVar, and `Job | None` return contract for `hydra_plugins/cluv/cluv_launcher.py`.

## Key `dirty-cluv` Modules

| Module | Role |
|---|---|
| `cluv/slurm.py` | Pure I/O-free parsers (`parse_sshare2`, `parse_sshare_fallback`, `parse_usable_gpus`, `parse_partition_topology`, `parse_reservations`, `parse_test_only_output`) |
| `cluv/cache.py` | Atomic `write_cache()`, `CachedClusterIntel` (15-min TTL), `ClusterOutcome`, `RemoteStagingRecord` ledger |
| `cluv/cli/intel.py` | Batched single-SSH-round-trip intel collector (Privacy-Mode safe) |
| `cluv/cli/selector.py` | Elimination-first filter, within-cluster dedup, deterministic ranker, bounded top-K `--test-only`, `ClusterScorer` plug-in protocol |
| `cluv/cli/advisor.py` | Optional env-configured OpenAI-compatible advisor with strict deterministic fallback |
| `cluv/cli/staging.py` | Home-cluster locality, ControlMaster diff-rsync, crash-safe staging ledger + shared-FS refcounting, tiny CPU setup job helper |
| `cluv/cli/submit.py` | Polite single-submit default + `--dry-run` + `--comment` audit tag + anti-churn warning + bounded `--race` opt-in |

## Testing

Run unit tests (offline, no SSH) inside a compute job on HPC clusters:
`pytest -m "not integration" tests/test_dirty_cluv.py tests/test_slurm.py tests/test_submit.py`
