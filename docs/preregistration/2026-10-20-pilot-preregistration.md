Frozen on 2026-10-20 at commit f5e38fbab795c11937f12ff463b3245e3a404ec4; no changes after real-data runs begin.

**Amendment, 2026-10-20 (before any real-data run; issue #5, API discovery):** the primary
model is changed from TabPFN-3 to TabPFN-3.5, at the user's explicit direction, because
TabPFN-3.5 superseded TabPFN-3 as Prior Labs' current release after this plan and
pre-registration were written. Every "TabPFN-3" reference below that names the primary
model is updated to "TabPFN-3.5" accordingly. No other hypothesis, threshold, or grid
cell changes; the H3 symmetry audit's "TabPFN v2" leg is unaffected by this amendment.

# Pre-registration: Go/No-Go for Full-Data Conformal Prediction with Tabular Foundation Models

Transcribed verbatim from `docs/planning/pilot-plan.md` (as of this commit), per the
pilot implementation handoff, issue #1.

## Pre-registered hypotheses and thresholds

Two hypotheses gate the decision (H1, H2); two shape how the paper is framed (H3, H4). Write these into a dated file in the repository before the first real-data run, so the decision cannot drift toward the results.

| ID | Hypothesis | Measured by | Threshold | Role |
| --- | --- | --- | --- | --- |
| H1 | Full-data CP is materially more efficient than split CP at small n | Relative reduction R = 1 − (metric of best full-data method) / (metric of best split variant), pools as in the grid below; metric = mean interval width (regression) or excess set size (classification) | Median R over repeats ≥ 0.10 on ≥ 3 of 4 datasets of a task type, at n = 50 or n = 100, TabPFN-3.5, α = 0.10 | **Gate** |
| H2 | All methods are valid in practice | Mean coverage over repeats, per dataset, n and method | ≥ 1 − α − 0.02 on ≥ 7 of 8 datasets; synthetic tests within their binomial 95% interval | **Gate** |
| H3 | The default package pipeline is not row-symmetric across leave-one-out calls, and the fixes make it so | Set-membership flip rate and largest probability change across 20 row permutations, default versus fixed pipeline | Material if flip rate ≥ 1% of test points or largest change ≥ 0.01 by default, and ≤ 1e-5 after fixes | Framing: GO-strong versus GO-efficiency |
| H4 | Naive full CP is inefficient because the model echoes a planted label | Mean predicted probability of a *wrong* planted label at the test point; full-CP versus ICJ+ excess set size | Confirmed if that probability ≥ 0.5 on average and full-CP excess size ≥ 2× that of ICJ+ | Framing: a mechanistic finding either way |

**Secondary contrasts (reported, not gating):** CV+ with K = 5 and 10 against best split; TabICLv2 as the robustness check for H1; α = 0.05 and 0.20; n = 200, where the gap is expected to shrink.

**Scope rule:** if only one task type passes H1, the full paper is scoped to that task type. Both passing means the full scope.

## Experimental grid

The grid crosses 2 main models × 3 sample sizes × 3 miscoverage levels × 8 datasets, with 10-20 repeats per cell; full CP runs on a reduced test set.

| Factor | Levels | Notes |
| --- | --- | --- |
| Models | TabPFN-3.5 (default checkpoint, primary); TabICLv2 (default v2 checkpoint, robustness); TabPFN v2 (symmetry audit only) | TabPFN v2 is included because its row signature can be switched on and off |
| Split CP (the competitor pool) | 80/20, 70/30, 50/50 context/calibration; each with residual or LAC scores, plus split CQR on the TFM's own quantiles for regression | "Best split" = the best of this pool per dataset and n, which gives split CP every advantage |
| Full-data CP (the challenger pool) | ICJ+ (jackknife+); CV+ with K = 5 and 10; cross-conformal CQR with K = 10 (regression); full CP (classification only) | Primary contrast uses the best of ICJ+, CV+ K = 10 and cross-conformal CQR |
| Classification scores | LAC (primary, smallest sets); APS (secondary) | CV+ for classification follows Romano et al. (2020) |
| Training sizes n | 50, 100, 200 | Subsampled, stratified for classification |
| Test set | Up to 500 held-out rows per repeat; 40 rows for full CP, which runs only at n = 50 and 100 with 10 repeats | Same test rows for every method within a repeat |
| Miscoverage α | 0.05, 0.10 (primary), 0.20 |  |
| Repeats | 20 at n = 50; 10 at n = 100 and 200 | Repeat r uses seed r for subsampling; model seeds fixed |
| Ensemble size | Package default, recorded; 1 estimator in the symmetry audit |  |

Because the comparison is best-versus-best within pre-specified pools, selection bias is symmetric: neither side gets to pick from a larger menu after seeing results.

## Datasets

Eight public OpenML tasks: four multiclass (4-10 classes) and four regression, each large enough that subsampling to n ≤ 200 leaves at least 300 test rows. IDs are taken from the dataset table of Biloš et al. (2026), so they are checkable; confirm each on OpenML when downloading.

| Dataset | Task | Rows | Features | Classes | OpenML task / dataset ID | Why included |
| --- | --- | --- | --- | --- | --- | --- |
| vehicle | Classification | 846 | 18 | 4 | 53 / 54 | Moderate difficulty, balanced classes |
| eucalyptus | Classification | 736 | 19 | 5 | 2079 / 188 | Mixed feature types |
| analcatdata\_dmft | Classification | 797 | 4 | 6 | 3560 / 469 | Hard task: large sets, room to improve |
| LED-display-domain-7digit | Classification | 500 | 7 | 10 | 125921 / 40496 | Many classes at small n; stresses CV+ folds |
| concrete\_compressive\_strength | Regression | 1,030 | 8 |  | 361237 / 44959 | Smooth, nonlinear target |
| energy\_efficiency | Regression | 768 | 8 |  | 361617 / 44960 | Low noise: tests sharp intervals |
| airfoil\_self\_noise | Regression | 1,503 | 5 |  | 361235 / 44957 | Larger pool for test rows |
| QSAR\_fish\_toxicity | Regression | 907 | 6 |  | 361621 / 44970 | Noisier target |

**Synthetic sanity sets (day 1, before any real data):**

- Regression: y = sin(x₁) + x₂² + heteroscedastic Gaussian noise, 5 features, with 5,000 test rows so true coverage is pinned to within about ±0.8 points.
- Classification: 5 classes from a known multinomial-logistic model, 5 features, 5,000 test rows.

**Contamination:** TabPFN-3.5 and TabICLv2 are both pretrained on synthetic data, so pretraining leakage from these OpenML tasks is not a concern.

## Metrics and analysis

The decision rests on paired, per-repeat effect sizes with bootstrap intervals; with four datasets per task type, significance tests have little power, so p-values are reported only as description.

**Efficiency (H1)**, over m test points with sets C(x\_j) or intervals \[l\_j, u\_j\]:

```latex
\text{Excess set size}=\frac{1}{m}\sum_{j=1}^{m}\max\big(\lvert C(x_j)\rvert-1,\,0\big),\qquad \text{Mean width}=\frac{1}{m}\sum_{j=1}^{m}(u_j-l_j)
```

```latex
R_r = 1-\frac{M_r(\text{best full-data method})}{M_r(\text{best split variant})},\qquad \text{H1 statistic}=\operatorname{median}_r R_r
```

Here M\_r is the efficiency metric in repeat r. Both arms use the same subsample and test rows in each repeat, so R\_r is a paired comparison. "Best" in each pool is chosen by median metric over repeats for that dataset and n, which favours split CP slightly because it has the larger pool.

**Secondary metrics:** singleton rate and empty-set rate (classification); interval score (regression), which penalizes misses as well as width:

```latex
IS_\alpha(l,u;y)=(u-l)+\tfrac{2}{\alpha}(l-y)\,\mathbf{1}\{y<l\}+\tfrac{2}{\alpha}(y-u)\,\mathbf{1}\{y>u\}
```

**Validity (H2):** mean coverage over repeats per dataset, n, α and method, with a 95% bootstrap interval over repeats.

**Uncertainty:** 2,000 bootstrap resamples of repeats for every reported median R and mean coverage. A Wilcoxon signed-rank test over repeats per dataset is reported for description only, never used for the decision.

**Pilot outputs** (the first drafts of the paper's exhibits):

- Table A: median R with 95% interval per dataset, n and model, at α = 0.10.
- Figure A: R against n per dataset, one line per model, a dashed line at R = 0.10.
- Table B: coverage per method, highlighting any cell below 1 − α − 0.02.
- Table C: symmetry audit, default versus fixed pipeline per model.
- Figure B: full CP versus ICJ+ excess set size, with the mean planted-label probability (H4).

## Decision rule

The checks run in a fixed order: correctness, then validity (H2), then efficiency (H1). Symmetry (H3) only decides which GO framing the paper takes.

Go/no-go decision flow · 4 checks, 4 outcomes.

A failure at either of the first two checks means fixing the code, not changing the plan; only H1 can send the project to the backup gap.

**Bottom line / go threshold (fixed before any result is seen):** a median reduction of at least 10% in interval width (regression) or excess set size (classification) versus the best split ratio, on at least 3 of 4 datasets per task type at n = 50 or n = 100, with mean coverage no lower than 1 − α − 0.02.

**Four possible outcomes**

| Outcome | Condition | What you do next |
| --- | --- | --- |
| GO-strong | Efficiency threshold met and the symmetry audit finds pipeline-level asymmetry that the fixes remove | Run the full 10-week plan; the symmetry finding is the headline |
| GO-efficiency | Efficiency threshold met; pipeline already symmetric once seeds and class mapping are fixed | Run the full plan; lead with efficiency and a validated recipe |
| PIVOT | Efficiency threshold missed | Switch to the backup gap (weighted CP under covariate shift), reusing the code |
| STOP and fix | Synthetic coverage tests fail or results are unstable across reruns | Fix the implementation before drawing any conclusion |

The rule is deliberately conservative: comparing against the best split ratio per dataset gives split CP every advantage, so a pass is hard to argue with.

## Risks and contingencies (the pre-agreed responses used as the borderline extension rule and the schedule-slip drop order)

Each contingency is decided now, so nothing during the pilot depends on seeing results first.

| Risk | Early sign | Pre-agreed response |
| --- | --- | --- |
| A package does not expose seed control, quantile output or a way to turn off subsampling | Day 1 wrapper build | Use whichever model allows it as primary (TabICLv2 is fully open); report the limitation |
| TabPFN v2 row signature cannot be switched off from the package | Day 2 audit | Report the default-pipeline audit only for that model; H3 still runs on TabPFN-3.5 and TabICLv2 |
| Classes vanish from CV+ folds (LED has about 5 rows per class at n = 50) | Day 3 fold logs | Stratified folds; K = 5 for LED at n = 50; count affected folds |
| GPU runs out of memory with batched queries | Day 1 timing run | Split test queries into smaller batches; the pass count is unchanged |
| Per-pass time above 1 s | Day 1 timing run | Cut ICJ+ to n ≤ 100 and full CP to 20 test points |
| Borderline H1 result (median R between 0.05 and 0.10) | Day 5 | One pre-specified extension only: 10 more repeats on the borderline datasets at n = 50 and 100, then decide; no further extensions |
| Schedule slips | Any day | Drop α = 0.05 and 0.20, then n = 200; never drop n = 50 or 100 |
| Licence conflict | Day 0 | The TabPFN-3.5 licence permits research and internal evaluation but not commercial use; check with your institution if the work is industry-funded |

## Compute budget

The pilot needs about 125,000 forward passes: roughly 4-35 GPU-hours depending on seconds per pass, which the day-1 timing run fixes. One consumer GPU (12 GB or more) or a Kaggle/Colab-class GPU is enough.

| Component | Passes per run | Runs | Total passes |
| --- | --- | --- | --- |
| Split CP (3 ratios; scores and CQR from the same call) | 3 | 640 | 1,920 |
| CV+ K = 5 | 5 | 640 | 3,200 |
| CV+ K = 10 (also serves cross-conformal CQR) | 10 | 640 | 6,400 |
| ICJ+ | n | 640 | 64,000 |
| Full CP (40 test points × classes; n = 50 and 100; 10 repeats) | 40 × K | 160 | 40,000 |
| Synthetic TFM coverage check | all methods | 40 | 8,720 |
| Symmetry audit | 20 permutations per setting | — | about 1,100 |
| **Total** |  |  | **about 125,000** |

Runs = 8 datasets × 2 models × (20 repeats at n = 50 + 10 at n = 100 + 10 at n = 200), except where noted. Miscoverage levels reuse the same calls, so α adds no passes.

| Seconds per pass | GPU-hours |
| --- | --- |
| 0.1 | 3.5 |
| 0.3 | 10.4 |
| 1.0 | 34.8 |

For scale, Biloš et al. measured about 1 s for a cold single-query TabPFNv2 call on an H100; warm, batched calls should be faster, and TabPFN-3 was reported up to 20× faster than TabPFN-2.5 (this comparison predates the amendment above and is background only; the day-1 timing run measures TabPFN-3.5 directly). **If the timing run shows more than 1 s per pass:** cut ICJ+ to n ≤ 100 and full CP to 20 test points, which roughly halves the total.

The full-CP test set was cut from 50 to 40 points and restricted to n = 50 and 100, because full CP otherwise dominates the budget.
