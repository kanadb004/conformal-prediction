# Pilot-lite amendment (2026-10-27)

This file records a scale-down of the pilot grid. It is an amendment, not an edit: nothing under
`docs/preregistration/` changes. The hypotheses H1-H4, every threshold and the decision order
(correctness, then H2, then H1; H3 for framing only) stay exactly as pre-registered
(`docs/preregistration/2026-10-20-pilot-preregistration.md`).

## Why

- **Deadline and free-tier cost.** The pre-registered grid is 94 chunks, about 45.6 T4-hours by the
  runner's estimate. The project has a hard budget of 3 hours of T4 wall time on the free tier.
- **The first real-data run lost its results.** It finished 3 chunks in 112 minutes (all TabPFN on
  `concrete`), then the Colab runtime expired before the results were downloaded. Zero real-data
  result files survive, so **no real-data result has been looked at**. Nothing below is informed by
  outcomes.
- The measured cost from that run is about 0.89 s per forward pass (TabPFN-3.5, regression, n = 50,
  including process start and model load).

## Grid (priority order = run order)

Every tier is ordered so that, if a session dies, the finished chunks are still balanced across
datasets. Regression datasets come first within a tier.

| Tier | What | Chunks | Repeats | Est. T4 min | Feeds |
| --- | --- | --- | --- | --- | --- |
| 1a | TabPFN, n = 50, main grid, all 8 datasets | 8 (`r0-5`) | 40 | 43 | H1, H2 |
| 1b | TabPFN, n = 50, main grid, all 8 datasets | 8 (`r5-10`) | 40 | 43 | H1, H2 |
| 2 | TabPFN, n = 100, main grid, ICJ+ off (CV+ and cross-conformal CQR only), all 8 | 8 (`r0-10`) | 80 | 25 | H1 (n = 100 arm), H2 |
| 3 | TabPFN, n = 50, full CP, 4 classification datasets, 20 test points | 4 (`r0-3`) | 12 | up to 23 | H4 |
| 4 | TabICLv2, n = 50, main grid, all 8 datasets | 8 (`r0-5`) | 40 | 28 | H1 robustness |
| | **Total** | **36** | | **about 162 (2.7 h)** | |

Session A is Tiers 1a and 1b (about 86 min). Session B is Tiers 2-4 (about 76 min). The authoritative
list is `run_order` in `configs/pilot_lite.yaml`; `scripts/run_pilot.py --pilot-config
configs/pilot_lite.yaml --list-chunks` prints it with per-chunk estimates. The original grid stays in
`configs/pilot.yaml`.

Kept: TabPFN-3.5, all three miscoverage levels (they cost nothing with the cache), n = 50 and
n = 100, all 8 datasets.

## What was dropped

- n = 200 everywhere.
- ICJ+ at n = 100 (it stays at n = 50).
- TabPFN repeats at n = 50: 20 reduced to 10.
- TabICLv2 at n = 100 and n = 200, and TabICLv2 full CP.
- Full CP at n = 100, and full CP beyond 3 repeats.

The pre-registered schedule-slip order is "drop α = 0.05 and 0.20, then n = 200; never drop n = 50
or 100". Here n = 200 goes first and the α levels stay. That is not a change of intent: α levels are
free under the cache below, so dropping them would save nothing.

## Forward-pass cache

Every method previously re-ran `fit_predict` per α, and again for calls that are byte-identical across
methods. The pre-registration already budgets for sharing these:

- *"Miscoverage levels reuse the same calls, so α adds no passes."*
- *"CV+ K = 10 (also serves cross-conformal CQR)"*.

The cache brings the code in line with that budget. It changes no method and no formula. Within one
process `fit_predict` is exactly deterministic (validation test 4: maximum difference 0.0), so a cache
hit returns what a recompute would. Identical calls:

| Duplicate | Why it is identical |
| --- | --- |
| α = 0.05 / 0.10 / 0.20 | Regression returns every α's quantiles in one call; classification probabilities do not depend on α |
| split residual and split CQR; split LAC and split APS | Same (context, calibration) and (context, query) calls |
| CV+ K = 10 and cross-conformal CQR K = 10 | Same `KFold(shuffle=True, random_state=repeat)` folds |
| Full CP across α | Same augmented calls |

Unique passes per repeat: n = 50 with ICJ+ is 6 + 5 + 10 + 50 = 71 (previously 261 for regression, 231
for classification); n = 100 without ICJ+ is 21; full CP is 20 × K for K classes instead of 60 × K.
The results table gains a `passes_executed` column (cache misses per repeat); `n_passes` keeps its
logical meaning, so the analysis is unchanged.

## Borderline extension

The pre-registered extension (median R in [0.05, 0.10) on a dataset: 10 more repeats at n = 50 and
n = 100 on that dataset, then decide) maps to TabPFN `r10-20` at n = 50 and at n = 100 on the borderline
datasets only: about 11 + 3 minutes per dataset. It is outside the 3 h budget and is not run without
the owner's explicit go-ahead.

## H2 evaluation

H2 is pre-registered as mean coverage over repeats *per dataset, n, α and method*. The analysis code
(`analysis.h2_outcome`) pooled coverage across all methods and both models within each (dataset, n, α)
group, which can hide a single under-covering method. It is corrected to group by (dataset, model, n,
α, method, score, split ratio, K) before any real-data analysis (issue #22). The rule is unchanged: a
dataset fails if any cell misses 1 − α − 0.02.

## Reduced power

Ten repeats at n = 50 instead of 20 widen the bootstrap intervals. At n = 50 with an 80/20 split the
calibration set has 10 points, so one cell's mean coverage over 10 repeats has a standard deviation of
about 0.027, and a chance miss of the 0.02 slack is plausible. The rule is still applied as
pre-registered. If H2 fails only on such cells, the outcome is reported with the cell's mean, interval
and repeat count and the decision is the owner's.

**The result of this study is a preliminary go/no-go, and the decision memo labels it as such.**
