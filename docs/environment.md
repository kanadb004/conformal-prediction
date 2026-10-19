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

Code moves through GitHub (`kanadb004/conformal-prediction`, private). `notebooks/colab_driver.ipynb`
clones it on Colab and links `results/runs/` to `MyDrive/conformal-prediction/results/runs`.

## Remote (Google Colab Pro)

To be recorded after first runtime: GPU model, CUDA, torch, tabpfn, tabicl, mapie versions,
checkpoint file names, seconds per forward pass.
