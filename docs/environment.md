# Environment record

## Local (CPU only)

- Apple M2, 8 cores, 16 GB RAM. No GPU/MPS use: all model code runs with `device="cpu"` locally.
- Role: development, correctness tests with scikit-learn models, analysis and figures.

Inventory of existing environments (2026-10-20). None has `tabpfn`, `tabicl`, `mapie` or `openml`.

| Environment | Python | Relevant packages present |
| --- | --- | --- |
| conda `safestreets` | 3.11.13 | torch 2.14.0, scikit-learn 1.7.0, numpy 1.26.4, pandas 3.0.5, scipy 1.15.3, matplotlib 3.10.3, pytest 9.1.1, pyarrow |
| conda `tf_env` / `pgvb` | 3.11.13 | scikit-learn 1.7.0, numpy, pandas, scipy, matplotlib, pytest (no torch) |
| conda `base` | 3.12.7 | scikit-learn 1.5.1, numpy, pandas, scipy, matplotlib, statsmodels, pytest (no torch) |
| conda `fuzzy-cache` | 3.10.19 | torch 2.3.0, scikit-learn 1.5.0 |
| system `/usr/local/bin/python3.11` | 3.11.4 | torch 2.6.0, scikit-learn 1.5.1, xgboost |
| uv-managed Pythons | 3.12.12 | interpreters only |

Missing everywhere: `tabpfn`, `tabicl`, `mapie`, `openml`, `catboost`, `lightgbm`.

Project environment: `.venv` (uv, Python 3.12.12), CPU-only, no torch / foundation models.
Created 2026-10-20 with numpy 2.5.4, pandas 3.0.6, scipy 1.18.1, scikit-learn 1.9.1, mapie 1.6.0,
openml 0.15.1, matplotlib 3.11.2, pytest 9.1.1.

## Work split

| Where | Pilot work |
| --- | --- |
| Local `.venv` (CPU) | Implementation; correctness tests 1-2 (scikit-learn synthetic coverage, MAPIE parity); OpenML download and caching; pre-registration; analysis, bootstrap, Tables A-C and Figures A-B |
| Colab GPU | Timing run; correctness tests 3-5 (TFM coverage, determinism, symmetry after fixes); symmetry audit; all real-data runs; full CP |

Code moves to Colab via `scripts/colab/ship.sh` (`git archive` + `colab upload`), never a
`git clone` -- no GitHub token lives on the VM (colab-usage-policy.md section 2).

## Remote (Google Colab; CPU for issue #5, T4 for issue #6)

Recorded 2026-10-20 from the `tfm-discovery` CPU session (issue #5 API discovery) and
the T4 validation sessions (issue #6: one CLI session, `t4-validate`, preempted
mid-run by free-tier reclamation; the rest via the manually-run
`notebooks/t4_validation.ipynb`; see `docs/colab-sessions.log`).

| Package | Version | Notes |
| --- | --- | --- |
| Python | 3.13.16 | Colab's default runtime |
| torch | 2.11.0+cu130 | CUDA build on the T4 sessions; CPU build (`2.11.0+cpu`) on the #5 CPU session |
| tabpfn | 9.2.0 | see below |
| tabicl | (no `__version__` attribute found; pinned by `checkpoint_version` instead) | see below |

**GPU:** Tesla T4, 15360 MiB, CUDA 13.0. Warm per-pass seconds (query batch
501): TabPFN-3.5 ~0.86-1.05s depending on n and task; TabICLv2 ~0.56-0.62s.
Full numbers and the resulting budget-rule decision are in
`docs/memos/validation-report.md` and `results/tables/timing.json`.

**TabPFN (`tabpfn==9.2.0`):**

- Versions are selected via `TabPFNClassifier.create_default_for_version(ModelVersion.V3_5)`
  (primary, per the 2026-10-20 amendment to the plan/pre-registration -- TabPFN-3.5
  superseded TabPFN-3) and `.V2` (symmetry audit only, issue #6). `ModelVersion` also lists
  `V2_5`, `V2_6`, `V3`, `V3_5_FAST`.
- `random_state` is a plain, mutable attribute on the estimator (`self.random_state = ...`),
  so the seed can be reset on an already-constructed instance without reloading weights.
- `n_estimators="auto"` is the ensemble-size default; an explicit int is never overridden.
  No context row-subsampling is enabled by default (`SUBSAMPLE_SAMPLES` in
  `inference_config` is unset), so there is nothing to disable there.
- Regression quantiles: `predict(X, output_type="main", quantiles=[...])` returns one dict
  with `mean`/`median`/`mode`/`quantiles` from a single forward pass -- confirmed exactly as
  the handoff doc guessed.
- Classification: `predict_proba(X)` ordered by `classes_`.
- **No "row signature" control exists anywhere in this installed version's source**
  (exhaustive grep for signature/exchangeable/permutation/positional-id terms across the
  whole package turned up nothing beyond unrelated Python-`inspect`-module hits). The
  pilot plan's own pre-agreed contingency applies: report the default-pipeline symmetry
  audit only for TabPFN v2; H3 still runs on TabPFN-3.5 and TabICLv2.
- `.fit()` requires a one-time license acceptance and a `TABPFN_TOKEN` from
  `https://ux.priorlabs.ai` (Licenses tab, then Account page for the API key) --
  **not** `HF_TOKEN`, which is what the handoff doc assumed. Resolved: the user
  accepted the TabPFN-3.5 license and added `TABPFN_TOKEN` to `.env`. Live-verified on
  the `tfm-verify` CPU session: real weights downloaded, `fit_predict` correct for both
  tasks (shapes, probabilities summing to 1, monotone quantiles). Two bugs were found
  and fixed along the way: `ModelVersion` lives in `tabpfn.constants`, not top-level
  `tabpfn`; and its enum values are dotted strings (`"v3.5"`, `"v2"`), not `"v3_5"`.
  **Resolved in issue #6** (deferred from #5): the same `TABPFN_TOKEN` also authorizes
  `ModelVersion("v2")` -- no separate license acceptance was needed for plain TabPFN v2.
  Live-verified on the T4 symmetry audit: all `ModelVersion("v2")` calls succeeded with
  no license error.

**TabICL (checkpoint `tabicl-classifier-v2-20260212.ckpt` / `tabicl-regressor-v2-20260212.ckpt`,
already "TabICLv2" per the plan):**

- `random_state` is likewise a plain mutable attribute; no license gate, `allow_auto_download`
  fetches the checkpoint without a token.
- `n_estimators` (default 8) is the ensemble size; no context row-subsampling parameter
  exists to disable.
- `predict_proba(X)` ordered by `classes_` -- empirically verified on CPU at a tiny scale:
  shape `(3, 2)`, rows summing to 1.0.
- Quantiles: `predict(X, output_type=["median", "quantiles"], alphas=[...])` -> a dict.
  The handoff doc's guessed `quantiles=` keyword does not exist (confirmed by a live
  `TypeError`); the real parameter is `alphas`. TabICLv2 does have usable quantiles, so
  CQR runs on both TabPFN-3.5 and TabICLv2 -- the plan's "TabICL has no quantiles" fallback
  (residual scores only) does not apply.
