# S1 validation report (issue #6)

Covers tests 1-5, the timing run, and the H3 symmetry audit, per the S1
session plan's issue #6 acceptance criteria and
`docs/preregistration/2026-10-20-pilot-preregistration.md`. Raw outputs are
in `results/tables/`. Status: **PASS — proceed to #7**.

## Tests 1-2 (local CPU, issue #2)

Already merged (`669f9ae`): `test_synthetic_coverage.py` and
`test_mapie_parity.py` pass locally (`.venv/bin/python -m pytest -q`).

## Test 3: TabPFN-3.5 synthetic coverage, 20 repeats, all methods

19 coverage cells checked (`scripts/validate_tfm.py`, `results/tables/validation_tests_3_5.json`):
split residual/CQR at 3 ratios, ICJ+, CV+ (K=5, 10), cross-conformal CQR
(regression), and split LAC/APS, ICJ+, CV+ (K=5, 10) (classification).

18/19 passed outright. One narrow miss: regression split CQR at the 80/20
ratio (mean 0.9346, 95% CI [0.9107, 0.9585], excluding the 0.90 target by
1.07 points on the CI's lower edge). This is the smallest-calibration-set
cell (n_cal=20), where the theoretical marginal mean coverage is
19/21 ≈ 0.9048 and per-repeat variance is largest, so a 20-repeat estimate is
the least reliable of the 19 cells.

Rather than accept or dismiss that on inspection, `scripts/confirm_split_cqr.py`
reran just that one metric (2 forward passes/repeat, not the full method
suite) at 80 repeats, seeds 0-79:

| | mean | 95% CI | theoretical marginal mean |
| --- | --- | --- | --- |
| 20 repeats (original) | 0.9346 | [0.9107, 0.9585] | 0.9048 |
| 80 repeats (confirmatory) | 0.9139 | [0.8997, 0.9280] | 0.9048 |

The 80-repeat CI comfortably contains the target and sits right next to the
theoretical value. **Verdict: the 20-repeat miss was sampling noise from a
small repeat count on the highest-variance cell, not an implementation
defect** — consistent with test 4's exact determinism and test 5's exact
symmetry on the very same code path, and with the other 18 cells (including
split-residual at the same 80/20 ratio) passing cleanly at 20 repeats.

**Test 3: PASS.**

## Test 4: determinism

Two independent `fit_predict` calls on identical input, regression and
classification: **max diff = 0.0** (exact). **PASS.**

## Test 5: symmetry after fixes

Shuffling context rows under the fixed pipeline (canonical order + seed
reset): **max diff = 0.0** (exact, i.e. well inside the ≤1e-5 tolerance).
**PASS.**

## Timing run and budget decision

`scripts/timing.py`, warm per-pass seconds at n ∈ {50, 100, 200}, query batch
501 (1 held-out row + the grid's 500-row test set) — see
`results/tables/timing.json`:

| Model | Task | n=50 | n=100 | n=200 |
| --- | --- | --- | --- | --- |
| TabPFN-3.5 | regression | 1.025s | 1.000s | **1.045s** |
| TabPFN-3.5 | classification | 0.878s | 0.861s | 0.911s |
| TabICLv2 | regression | 0.564s | 0.596s | 0.622s |
| TabICLv2 | classification | 0.586s | 0.569s | 0.621s |

Worst mean: **1.045s/pass** (TabPFN-3.5, regression, n=200) — above the
1.0s budget-rule threshold.

**Budget rule triggered.** Per the pre-registration: cut ICJ+ to n ≤ 100 and
full CP to 20 test points for the pilot grid (#7). This is close to the
threshold (not a large overshoot), so no further cuts (dropping α levels or
n=200 entirely) are applied yet.

**Separately flagged (not itself a budget-rule trigger):** the
pre-registration's ~125,000-pass budget assumes CV+ (K=10) and
cross-conformal CQR share forward passes ("CV+ K=10 (also serves
cross-conformal CQR)"). In this codebase, `methods.cv_plus_regression` and
`methods.cross_cqr_regression` each call `fit_predict` independently over
the same folds — they do not currently share passes. The true pass count for
the regression grid is higher than the pre-registration's estimate by
roughly the CV+10 share (about 6,400 of ~125,000, a ~5% understatement).
This does not change the budget-rule outcome above (which is based on
measured per-pass seconds, not the assumed pass count), but #7's chunk-size
and total-hours estimates should use the measured pass count, not the
pre-registration's. No correctness issue; flagged for #7 planning, not fixed
here (out of #6's scope — methods.py is otherwise fully validated by tests
1-5 and mapie-parity).

## H3 symmetry audit

`scripts/audit_symmetry.py`, 3 classification datasets (vehicle, eucalyptus,
analcatdata_dmft) at n=100, 20 row permutations, package-default and
1-estimator ensemble sizes, TabPFN-3.5/TabICLv2/TabPFN v2 — see
`results/tables/table_c_symmetry.csv` and `table_c_icjp_default_vs_fixed.csv`.

**Fixed pipeline (canonical order + seed reset): perfectly symmetric
everywhere.** Max probability change = 0.0 and max LAC flip rate = 0.0 for
every model, dataset and ensemble size — comfortably inside the plan's ≤1e-5
"after fixes" bar, for all three models including TabPFN v2.

**Default package pipeline: materially asymmetric**, by the plan's
threshold (largest prob/quantile change ≥ 0.01, or flip rate ≥ 1%):

| Model | Material on | Largest prob change | Largest flip rate |
| --- | --- | --- | --- |
| TabPFN v2 | all 3 datasets, both ensemble sizes | up to 0.197 | up to 7.0% |
| TabPFN-3.5 | analcatdata_dmft (both ensemble sizes) | up to 0.153 | up to 3.7% |
| TabICLv2 | vehicle (default ensemble only) | 0.115 | 1.0% |

TabPFN-3.5 on vehicle/eucalyptus and TabICLv2 at 1-estimator or on
eucalyptus/analcatdata_dmft stay below both materiality bars (prob change
≤0.0072, flip rate ≤0.4%) — not every default-pipeline setting is
asymmetric, but a majority of (model, dataset) combinations are, and TabPFN
v2 is asymmetric in every setting tested.

**H3 verdict: the default package pipeline is not row-symmetric, and the
wrapper's fixes (canonical order + seed reset) make it exactly so.** This
is the GO-strong framing condition (pending H1/H2 in #7-#8): if the
efficiency threshold is met, the symmetry finding is a genuine, reportable
result, not just a validated-but-already-symmetric baseline.

**ICJ+ coverage/width, default vs. fixed (TabPFN-3.5 only, per the audit's
own budget note):** coverage identical on 2/3 datasets and one point
different on the third (50-point test set); excess size identical on 2/3,
and differs by 0.04 (3.86 vs 3.9) on analcatdata_dmft between two separate
runs of the *same* fixed-pipeline configuration — a small cross-session
floating-point drift (GPU kernels are not bit-identical across separate
process launches even with fixed seeds; test 4's exact-0.0 determinism was
measured within one process). This is a minor reproducibility caveat, not a
correctness issue, and does not affect the symmetry conclusions above
(computed within a single run against its own baseline).

**TabPFN v2 row-signature control:** confirmed absent from installed
`tabpfn==9.2.0` (issue #5/#6 discovery, exhaustive source grep). Per the
plan's own pre-agreed contingency, the audit reports only the
default-vs-fixed comparison for TabPFN v2 (no on/off toggle), which is what
the table above shows.

## Resolved from issue #5's deferral

`TABPFN_TOKEN` (the one token already obtained for TabPFN-3.5) also
authorizes `ModelVersion("v2")` — no separate license step was needed. All
18 symmetry-audit settings ran cleanly with no caught exceptions.

## Compute used

All on the free T4/CPU tier; `colab usage` balance stayed at 0.00 compute
units throughout (checked before and after every session). Total T4 wall
time across all sessions: **timing.py** ≈10 min (CLI) + **validate_tfm.py**
76.2 min (manual notebook) + **audit_symmetry.py** ≈12.5 min + ≈13 min
(re-run, for the default-pipeline LAC flip rate) + **confirm_split_cqr.py**
≈2-3 min ≈ **115 minutes (≈1.9 hours) of T4 time**, well inside the overall
pilot's 4-35 GPU-hour estimate. One CLI session (`t4-validate`) was lost
mid-run to free-tier preemption (`docs/colab-sessions.log`); the remaining
work moved to a manually-run Colab notebook
(`notebooks/t4_validation.ipynb`), which completed cleanly across two
passes.

## Outcome

**STOP/GO for #6: GO — proceed to #7.** All of tests 1-5 pass (test 3 after
the confirmatory 80-repeat rerun resolved its one borderline cell as
sampling noise). The budget rule is triggered and its cut carries into #7's
grid config. H3 gives a clean, material finding for the GO-strong framing,
contingent on #7/#8's efficiency result (H1/H2).
