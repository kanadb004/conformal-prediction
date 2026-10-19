# Training-Free Full-Data Conformal Prediction with Tabular Foundation Models

In-context jackknife+, CV+ and full conformal prediction built on pretrained tabular
foundation models (TabPFN-3, TabICLv2, TabPFN v2), with a row-symmetry audit of the
inference pipeline.

Current phase: **pilot (go/no-go)**, see `docs/planning/pilot-plan.md`.

## Layout

```
docs/
  planning/          research-gap blueprint and pilot plan
  preregistration/   dated hypotheses and thresholds, committed before real-data runs
  memos/             decision memos
src/tfmcp/           wrapper A(context_X, context_y, query_X) and conformal methods
tests/               correctness tests (synthetic coverage, MAPIE parity, determinism, symmetry)
configs/             experiment grids (datasets, n, alpha, methods, repeats)
scripts/             one entry point per experiment / table / figure
notebooks/           Colab driver notebooks (GPU runs)
data/                raw and processed datasets (not tracked)
results/
  runs/              raw per-run outputs (not tracked)
  tables/            Tables A-C
  figures/           Figures A-B
paper/               manuscript sources
```

## Compute

Local machine is CPU-only and is used for code, tests with scikit-learn models and
analysis. All foundation-model runs execute on a Google Colab GPU runtime.
