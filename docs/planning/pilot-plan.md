# Pilot Plan: Go/No-Go for Full-Data Conformal Prediction with Tabular Foundation Models

Oct 20, 2026 · @Kanad Bhattacharya

**Amendment, 2026-10-20 (before any real-data run; issue #5, API discovery):** the primary
model is changed from TabPFN-3 to TabPFN-3.5, at the user's explicit direction, because
TabPFN-3.5 superseded TabPFN-3 as Prior Labs' current release after this plan was written.
Every "TabPFN-3" mention below that names the primary model is updated to "TabPFN-3.5"
accordingly; the review-table row below is left as the historical record of what was
checked at the time and is not itself updated. The H3 symmetry audit's "TabPFN v2" leg is
unaffected.

## Bottom line

In five working days and roughly 4-35 GPU-hours on one GPU, this pilot decides whether the full paper is worth ten weeks. It asks one primary question: at n ≤ 200 training rows, do in-context jackknife+ (ICJ+) and CV+ on TabPFN-3.5 and TabICLv2 give materially tighter prediction sets and intervals than the *best* split-conformal variant, at the same coverage?

**Go threshold (fixed before any result is seen):** a median reduction of at least 10% in interval width (regression) or excess set size (classification) versus the best split ratio, on at least 3 of 4 datasets per task type at n = 50 or n = 100, with mean coverage no lower than 1 − α − 0.02.

**Four possible outcomes**

| Outcome | Condition | What you do next |
| --- | --- | --- |
| GO-strong | Efficiency threshold met and the symmetry audit finds pipeline-level asymmetry that the fixes remove | Run the full 10-week plan; the symmetry finding is the headline |
| GO-efficiency | Efficiency threshold met; pipeline already symmetric once seeds and class mapping are fixed | Run the full plan; lead with efficiency and a validated recipe |
| PIVOT | Efficiency threshold missed | Switch to the backup gap (weighted CP under covariate shift), reusing the code |
| STOP and fix | Synthetic coverage tests fail or results are unstable across reruns | Fix the implementation before drawing any conclusion |

The rule is deliberately conservative: comparing against the best split ratio per dataset gives split CP every advantage, so a pass is hard to argue with.

## What the final Gemini review changed

Six of the review's nine points were adopted as stated, two were corrected, and one citation could not be confirmed.

| Point in the review | Verdict | Evidence checked | Effect on this pilot |
| --- | --- | --- | --- |
| TabPFN-3 is released and pretrained only on synthetic data | Confirmed | [Model card](https://huggingface.co/Prior-Labs/tabpfn_3): synthetic-only training; licence permits research and internal evaluation, bars commercial use | Primary model |
| Deng et al. is published in IEEE Signal Processing Letters | Confirmed | [Repository record](https://nul.repository.guildhe.ac.uk/view/creators/Deng=3AWeicao=3A=3A.default.html): vol. 33, pp. 311-315 | Cite the journal version in the paper |
| Huang et al. tested in-context CP under distribution shift | Confirmed | [PMLR 289:67-90](https://proceedings.mlr.press/v289/huang25a.html) | Relevant only to the backup gap |
| Johnson et al. appeared in Computing in Science & Engineering (DOI 10.1109/MCSE.2026.3701626) | Not confirmed | Searches return only the [arXiv version](https://arxiv.org/pdf/2606.01427) | Cite arXiv until the DOI resolves |
| Full CP inflates sets through "self-matching" | Adopted as a hypothesis, not a fact | Plausible for TabPFN, whose readout is a sharp attention vote (top weight 0.925); TabICLv2 reads out by class prototypes and may self-match less ([Biloš et al.](https://arxiv.org/pdf/2605.21288)) | Tested as H4 on both models |
| Split CP at n\_cal = 10, α = 0.10 gives "infinite intervals" | Wrong detail, right idea | The rank is the 10th of 10, the maximum residual: wide but finite. Intervals become infinite only when n\_cal < 1/α − 1 (n\_cal ≤ 18 at α = 0.05; ≤ 8 at α = 0.10) | Infinite-interval rate is logged; it occurs here at n = 50 with 80/20 or 70/30 splits and α = 0.05 |
| Compare several split ratios, not one | Adopted | Standard practice; a single ratio would be a straw man | 80/20, 70/30 and 50/50, judged against the best |
| Use excess set size and multiclass tasks for classification | Adopted | Binary tasks with near-singleton sets leave no room to improve | 4 tasks with 4-10 classes; excess size, singleton and empty-set rates |
| Use interval score alongside width for regression | Adopted | Interval score penalizes misses as well as width | Reported as a secondary metric |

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

Eight public OpenML tasks: four multiclass (4-10 classes) and four regression, each large enough that subsampling to n ≤ 200 leaves at least 300 test rows. IDs are taken from the dataset table of [Biloš et al. (2026)](https://arxiv.org/pdf/2605.21288), so they are checkable; confirm each on OpenML when downloading.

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

## Implementation protocol

Every method calls one function, `A(context_X, context_y, query_X)`, which *is* the algorithm the guarantees refer to; all symmetry fixes live inside it so no method can bypass them.

**1. The algorithm wrapper A**

- **Canonical row order:** sort context rows by a fixed hash of each row's feature and label bytes before every call.
- **Seeds:** reset the same model seed at the start of every call, so each leave-one-out, fold and augmented call runs the identical algorithm.
- **Global class mapping:** encode labels to 0…K−1 once, from the full label set, before any splitting. A class missing from a fold's context gets probability 0, which is logged.
- **No subsampling:** disable any random context subsampling; record the ensemble size the package uses.
- **Outputs:** class probabilities (classification); median and the α/2 and 1 − α/2 quantiles from the model's predictive distribution (regression), via each package's quantile output.
- **Versions:** log package versions, checkpoint file names and GPU model in every results file.

**2. Methods built on A**

- **Split CP:** one call with the context part; scores on the calibration part.
- **CV+ (K folds):** K calls, each with one fold held out; every call predicts the held-out fold and all test rows in the same batch. Folds are stratified for classification.
- **ICJ+ (jackknife+):** n calls, each leaving one row out and predicting that row plus all test rows in one batch.
- **Cross-conformal CQR (regression, K = 10):** as CV+, with the CQR score max(q̂\_lo − y, y − q̂\_hi).
- **Full CP (classification only):** for each of 40 test points and each label y, one call with context D ∪ {(x, y)} that queries all n + 1 feature rows; the p-value counts scores at least as large as the test point's own score, and y is kept when it exceeds α. The same calls log the model's probability for the planted label at x, which is H4's measurement.

**3. Edge cases**

- **Infinite split intervals:** when the required rank exceeds n\_cal, the interval is infinite. Log the rate; H1 uses medians over repeats, so a few infinite repeats count as losses without breaking the average.
- **Empty sets:** count as size 0 in set size, and log the empty-set rate separately.
- **Ties:** APS uses randomized tie-breaking with logged random draws; LAC ties are broken conservatively, keeping the label.

**4. Correctness tests: all must pass before real data (failure means STOP and fix)**

1. **Conformal code test:** run every method with a fast scikit-learn model (Ridge or logistic regression) on the synthetic sets for 500 repeats; mean coverage must sit within the binomial band for split and full CP and at or above 1 − 2α for ICJ+/CV+.
2. **MAPIE parity:** with the same scikit-learn model and the same folds, your CV+ and jackknife+ intervals must match MAPIE's `CrossConformalRegressor` and `CrossConformalClassifier` to numerical tolerance.
3. **TFM coverage check:** 20 repeats with TabPFN-3.5 on each synthetic set; coverage within tolerance.
4. **Determinism:** two runs with the same seed and data agree to 1e-6.
5. **Symmetry after fixes:** shuffling context rows changes no output beyond 1e-5.

**5. Symmetry audit (feeds H3)**

Run this on TabPFN-3.5, TabICLv2 and TabPFN v2, each with the default package pipeline and the fixed wrapper, on 3 datasets at n = 100. For each, predict a fixed test set under 20 random row orders and record the largest probability or quantile change and the share of test points whose LAC set membership flips. For TabPFN v2, also switch the row signature on and off, following the procedure in Biloš et al.'s appendix and released code. Finally, compute ICJ+ intervals with the default and the fixed pipeline and compare their coverage and width.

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

&#91;embedded content: go/no-go decision flow · 4 checks, 4 outcomes\]

A failure at either of the first two checks means fixing the code, not changing the plan; only H1 can send the project to the backup gap.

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

## Schedule

Five working days plus a half-day setup; long runs go overnight, so GPU time does not dictate the calendar.

**Day 0: setup (half a day)**

- [ ] Read the TabPFN-3.5 licence; install `tabpfn`, `tabicl`, `mapie`, `openml`, `scikit-learn`; download the TabPFN-3.5 and TabICLv2 checkpoints; confirm the GPU is visible.
- [ ] Commit the dated pre-registration file: hypotheses, thresholds, grid and decision rule exactly as written in this plan.

**Day 1: build and validate the conformal code**

- [ ] Implement the wrapper A with all symmetry fixes, then split CP, CV+, ICJ+, cross-conformal CQR and full CP on top of it.
- [ ] Pass correctness tests 1 and 2 (scikit-learn synthetic coverage; MAPIE parity).
- [ ] Timing run: seconds per pass for each model at n = 50, 100 and 200; apply the budget rule if above 1 s.

**Day 2: validate the foundation models; symmetry audit**

- [ ] Pass correctness tests 3-5 (TFM synthetic coverage, determinism, symmetry after fixes). Failing any means STOP and fix.
- [ ] Run the symmetry audit (H3) and save Table C.
- [ ] Download and cache the 8 OpenML tasks; check IDs, row counts and class counts against the dataset table.

**Day 3: regression runs**

- [ ] Run all methods on the 4 regression datasets, saving every run to disk so a crash can resume.
- [ ] Start classification runs overnight.

**Day 4: classification and full CP**

- [ ] Finish classification runs; run full CP with H4 logging.
- [ ] Re-run two randomly chosen cells from scratch to confirm results reproduce.

**Day 5: analysis and decision**

- [ ] Produce Tables A-C and Figures A-B.
- [ ] Apply the decision rule mechanically, as pre-registered, and write a one-page decision memo.
- [ ] On GO, update the blueprint's ten-week timeline; on PIVOT, start scoping the backup gap with the same code.

## Risks and contingencies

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

## Deliverables at the end of day 5

Whatever the decision, the pilot leaves reusable assets; on GO, most of them become the paper's first exhibits and code.

- **Decision memo (one page):** the H1-H4 outcomes, the decision branch taken, and the reason in one sentence.
- **Pre-registration file:** dated, committed before real-data runs, unchanged afterwards.
- **Code repository:** the wrapper A, all five methods, correctness tests, and one script per table and figure.
- **Results:** raw per-run files (one row per dataset, n, model, method, repeat), Tables A-C and Figures A-B.
- **Environment record:** package versions, checkpoint names, GPU model, seconds per pass.

## Sources

**Models and tools**

- [TabPFN-3 model card (licence, synthetic-only training)](https://huggingface.co/Prior-Labs/tabpfn_3) · [TabPFN-3 technical report](https://arxiv.org/abs/2605.13986) (TabPFN-3.5 is now the primary model per the 2026-10-20 amendment above; its model card and technical report link are not yet added here pending a verified source)
- [TabICLv2 code and checkpoints](https://github.com/soda-inria/tabicl) · [TabICLv2 paper](https://huggingface.co/papers/2602.11139)
- [MAPIE v1 cross-conformal classes](https://mapie.readthedocs.io/en/latest/v1_release_notes.html)

**Methods**

- [Barber et al., Predictive inference with the jackknife+ (Annals of Statistics, 2021)](https://projecteuclid.org/journals/annals-of-statistics/volume-49/issue-1/Predictive-inference-with-the-jackknife/10.1214/20-AOS1965.pdf)
- [Romano, Sesia and Candès, Classification with valid and adaptive coverage (NeurIPS 2020)](https://arxiv.org/abs/2006.02544)
- [Romano, Patterson and Candès, Conformalized quantile regression (NeurIPS 2019)](https://arxiv.org/abs/1905.03222v1)
- [Mukherjee et al., Predictive inference is really free with in-context learning (ICJ+)](https://iclr.cc/virtual/2025/32877)

**Evidence used in this plan**

- [Biloš et al., A mechanistic study of tabular foundation models (2026): invariance, readouts, dataset IDs, per-call cost](https://arxiv.org/pdf/2605.21288)
- [Deng et al., IEEE Signal Processing Letters vol. 33 record](https://nul.repository.guildhe.ac.uk/view/creators/Deng=3AWeicao=3A=3A.default.html)
- [Huang et al., PMLR 289:67-90](https://proceedings.mlr.press/v289/huang25a.html)
- [Johnson et al. (arXiv version)](https://arxiv.org/pdf/2606.01427)

**Companion document:** the research gap blueprint this pilot gates, [Research Gap Blueprint](research-gap-blueprint.md).
