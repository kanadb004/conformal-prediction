# Research Gap Blueprint: Training-Free Full-Data Conformal Prediction for Tabular Foundation Models

Oct 20, 2026 · @Kanad Bhattacharya

## Bottom line

**Recommended gap:** training-free, full-data conformal prediction (jackknife+, CV+ and full/transductive CP) built on *pretrained* tabular foundation models (TabPFN-3, TabPFN v2, TabICLv2), tested on real small-sample tabular data. Every conformal study of tabular foundation models found so far uses split conformal, which withholds 20-50% of an already small dataset; every in-context full-CP method found so far uses a custom transformer trained on synthetic or few-shot tasks, never an off-the-shelf tabular foundation model on real tables.

**Why it suits a fast IEEE Access / Frontiers paper:** one GPU, public data, no model training, guarantees borrowed from established theory (Barber et al., 2021), and a measurable win (smaller prediction sets at the same coverage when n is small). A genuinely new technical piece, the row-symmetry audit and fix, lifts it above "apply method X to model Y".

**Honest caveat:** no gap makes first-round acceptance foolproof; outcome still depends on execution, writing and reviewer draw. This area is moving fast (at least six related preprints on TFM uncertainty and behaviour appeared May-Oct 2026), so the claim should be staked with an arXiv preprint within about 8-10 weeks. What can be stated: as of 20 Oct 2026, searches across arXiv, OpenReview, ICLR/ICML/ESANN proceedings and the main TFM benchmarks found no paper doing this.

## How candidates were screened

Eight popular "obvious gap" ideas were rejected because 2025-2026 work already covers them; a reviewer would cite these papers back at you.

| Candidate gap | Verdict | Papers that already cover it |
| --- | --- | --- |
| TabPFN robustness to missing data (MNAR) | Covered | [Structural missingness benchmark, 50 methods incl. TabPFN](https://arxiv.org/pdf/2601.18500); [TabPFN fairness under MNAR shift](https://arxiv.org/abs/2601.17912v2); [CP for TabPFN with missing data](https://openreview.net/pdf?id=TnZcC7GXI5) |
| Calibration of time-series foundation models | Covered | [Beyond Accuracy: are TSFMs well-calibrated?](https://arxiv.org/pdf/2510.16060); [zero-shot TSFM reliability benchmark](https://arxiv.org/pdf/2609.25788); [conditional coverage via GARCH, ICLR 2026](https://iclr.cc/virtual/2026/10013844); [TSFM post-training survey](https://arxiv.org/pdf/2607.20002) |
| Uncertainty / conformal benchmark of tabular FMs | Covered (split CP only) | [High Performance, Low Reliability, ESANN 2026](https://arxiv.org/pdf/2605.28554); [TabPFN vs Gaussian processes](https://arxiv.org/pdf/2606.01427); [C-USIM conditional coverage](https://arxiv.org/pdf/2609.34887) |
| Tabular FMs for survival analysis | Covered | [TFMs can do survival analysis](https://arxiv.org/abs/2601.22259v1); [SurvPFN](https://huggingface.co/papers/2606.04564.md); [survival-aware adaptation](https://arxiv.org/abs/2606.12006) |
| Benchmark contamination in real-data TFMs | Largely covered | [TabPFN-2.5 dedup appendix](https://arxiv.org/pdf/2511.08667); [FlexTab contamination study](https://arxiv.org/pdf/2606.30336); [Illusion of Generalization](https://arxiv.org/html/2602.04031v1) |
| Non-IID generalization of TFMs | Covered | [BeyondArena, 142 datasets](https://arxiv.org/abs/2606.30410) |
| LLM calibration in low-resource languages | Covered | [Multilingual calibration after instruction tuning, EACL 2026](https://arxiv.org/abs/2601.01362v1); [multilingual QA calibration](https://arxiv.org/pdf/2311.08669) |
| Statistical power of multi-dataset ML comparisons | Mature literature | [Demsar 2006](https://www.jmlr.org/beta/papers/v7/demsar06a.html); [Bouthillier et al.](https://arxiv.org/pdf/2103.03098); [Multiple Comparison Matrix](https://arxiv.org/pdf/2305.11921) |

The screening exposed one consistent hole: every conformal study of tabular FMs above uses *split* conformal, and nobody exploits the fact that these models "retrain" for free.

## The selected gap

**Gap statement:** no published study develops or benchmarks data-efficient conformal methods (full CP, jackknife+, CV+) that use the zero-retraining property of pretrained tabular foundation models on real tabular data, and none checks whether these models meet the row-symmetry assumption those guarantees need.

**Why it matters:** split conformal sacrifices a calibration set, which hurts most exactly where TabPFN-style models are used: datasets of a few hundred rows. For a TFM, a leave-one-out "refit" is just another forward pass with a different context, so jackknife+ and full CP become cheap.

| Closest work | What it does | What it leaves open |
| --- | --- | --- |
| [Huang et al., AABI 2025](https://www.alphaxiv.org/overview/2504.15722) | Full CP via in-context learning | Custom transformer; noisy linear regression only |
| [Mukherjee et al., ICLR 2025 workshop (ICJ+)](https://iclr.cc/virtual/2025/32877) | In-context jackknife+ with coverage proof | Custom transformer; synthetic i.i.d. data, five function classes |
| [Deng et al., 2025 (E-ICL+FCP)](https://arxiv.org/pdf/2509.01840v3) | CP-aware meta-training for in-context full CP | QPSK demodulation and CIFAR-FS, n = 19; classification only; authors list regression and real-world use as future work |
| [De Melo Costa et al., ESANN 2026](https://arxiv.org/pdf/2605.28554) | 4 TFMs on 112 TALENT datasets under CP | Split CP only, fixed 80/20 train/calibration split |
| [Braun et al., ICML 2026](https://arxiv.org/pdf/2512.11779) | Conditional-coverage metric (ERT); TFMs used as the diagnostic classifier | Split CP; TFM is the evaluator, not the base predictor |
| [C-USIM, 2026](https://arxiv.org/pdf/2609.34887) | HPD split CP for TabPFN/TabICL regression | Split CP only |
| [Valid for Free, Oct 2026](https://arxiv.org/pdf/2610.08564) | Split CP for training-free TabICL on graphs | Split CP; graph node classification |
| [Rundel et al., 2024](https://arxiv.org/abs/2403.10923v2) | Uses in-context learning for exact leave-one-out refits (Shapley, LOCO) | Explainability, not conformal prediction: the key precedent that the trick is sound |
| [Bilos et al., 2026](https://arxiv.org/pdf/2605.21288) | All three backbones are row-invariant by architecture (TabPFNv2 carries a row signature that can be disabled); column and class-label invariance fail, and released packages ensemble over shuffles to approximate them | Never connected to the validity of leave-one-out or full-CP calls |

The combination of the last two rows is your novelty hook: TFMs make leave-one-out free and their backbones are row-invariant, but the shipped inference pipeline (row signature, ensemble seeds, feature and class shuffles, preprocessing fitted on the context, label encoding read from the context) can make each leave-one-out or augmented call a slightly different algorithm, which is exactly what the full CP and jackknife+ guarantees forbid ([Barber et al., Annals of Statistics 2021](https://projecteuclid.org/journals/annals-of-statistics/volume-49/issue-1/Predictive-inference-with-the-jackknife/10.1214/20-AOS1965.pdf); [Barber et al., 2023](https://arxiv.org/pdf/2202.13415)).

## Why it can be published quickly

The paper scores on all four things IEEE Access and Frontiers reviewers check: novelty that is easy to verify, sound methods, reproducible experiments and practical value.

- **Clean novelty claim.** "First systematic study of training-free full-data conformal prediction with pretrained tabular foundation models on real benchmarks" is checkable, and the table above is your related-work section.
- **A built-in expected win.** TabPFN's Nature paper reports it matches default CatBoost with only half the training samples ([Hollmann et al., 2025](https://www.nature.com/articles/s41586-024-08328-6)), so returning the withheld calibration rows to the context should visibly sharpen sets at small n.
- **Validity is not at risk.** Coverage theory is inherited from jackknife+/CV+/full CP; your job is to verify assumptions, not prove new theorems.
- **Modest compute.** TabPFN v2.5 inference on small contexts takes about 1-5 s on a consumer RTX 3060 even with 5,000 query rows ([Johnson et al., 2026](https://arxiv.org/pdf/2606.01427)). Jackknife+ at n = 500 is 500 such passes per run.
- **A genuine technical extra.** The symmetry audit plus a canonical-ordering fix (Methods) is new, simple and directly useful to practitioners.

**Main risks and mitigations**

| Risk | Likelihood | Mitigation |
| --- | --- | --- |
| Someone else posts the same idea first | Medium: the field is hot | Post to arXiv as soon as the core results exist (week 6) |
| Reviewer calls it "incremental" | Medium | Lead with the symmetry finding, the cost analysis and a decision guide; release a pip package |
| Full CP for regression too slow | Low-medium | Do full CP for classification; use jackknife+/CV+ for regression |
| Data contamination (Real-TabPFN trained on OpenML tables) | Medium | Use TabPFN-3 (synthetic-only pretraining) and TabICLv2; drop datasets listed in Real-TabPFN's training table |
| Model licence limits | Low | TabPFN-3 weights ship under tabpfn-3-license-v1.0, and Biloš et al. excluded v2.5/v2.6 for licence reasons; read the terms before publishing code |

## Proposed paper

**Working title:** *Conformal Prediction Without the Split: Training-Free Jackknife+, CV+ and Full Conformal Inference with Tabular Foundation Models*

**Research questions**

1. **Efficiency:** at the same nominal coverage, how much smaller are prediction sets and intervals from in-context full-data CP than from split CP, and at what sample size n does the advantage vanish?
2. **Validity:** do marginal and conditional coverage hold in practice, given that TFMs are only approximately row-permutation invariant?
3. **Symmetry:** how large are the row-order effects in TabPFN and TabICL, and does canonical row ordering restore exact guarantees at no accuracy cost?
4. **Cost:** what is the wall-clock price relative to split CP on a TFM and to classical jackknife+/CV+ on gradient-boosted trees?
5. **Guidance:** which variant should a practitioner choose for a given n, task type and number of classes?

**Contributions to claim**

- In-context jackknife+, CV+ and full CP for pretrained TFMs, covering both classification and regression.
- The first audit of row-order symmetry in TFMs as a conformal-validity question, with a canonical-ordering fix that makes the guarantees exact.
- A benchmark on roughly 50 real datasets across five sample sizes, against GBDT and Gaussian-process baselines.
- A decision guide and an open-source package (MAPIE-compatible wrapper).

## Methods

Every method treats the frozen TFM as a learning algorithm A(D) = f(D, ·): "refitting" on a subset of the data means one forward pass with that subset as context.

**1. In-context jackknife+ (regression; extends ICJ+ of Mukherjee et al. from toy transformers to pretrained TFMs).** For each i, the leave-one-out model is the TFM with row i removed from the context; one pass returns both its prediction at X\_i and at every test point.

```latex
\hat C(x)=\Big[\hat q^{-}_{\alpha}\{\hat\mu_{-i}(x)-R_i\},\ \hat q^{+}_{\alpha}\{\hat\mu_{-i}(x)+R_i\}\Big],\qquad R_i=\lvert Y_i-\hat\mu_{-i}(X_i)\rvert,\quad \hat\mu_{-i}(\cdot)=f\big(D_n\setminus\{(X_i,Y_i)\},\cdot\big)
```

Guarantee: coverage at least 1 − 2α for any symmetric algorithm, close to 1 − α under stability ([Barber et al., 2021](https://projecteuclid.org/journals/annals-of-statistics/volume-49/issue-1/Predictive-inference-with-the-jackknife/10.1214/20-AOS1965.pdf)).

**2. In-context CV+ (classification and regression).** K passes (K = 5 or 10), each with one fold held out; for classification use the CV+ construction with APS scores from [Romano et al., 2020](https://arxiv.org/abs/2006.02544).

**3. In-context full CP (classification).** For a test point x and each candidate label y, place (x, y) in the context and score all n + 1 rows in the same pass.

```latex
p^{y}(x)=\frac{1+\sum_{i=1}^{n}\mathbf{1}\{s_i^{y}\ge s_{n+1}^{y}\}}{n+1},\qquad \hat C(x)=\{y:\ p^{y}(x)>\alpha\},\qquad s_i^{y}=s\big(X_i,Y_i;\ f(D_n\cup\{(x,y)\},\cdot)\big)
```

Guarantee: exact 1 − α marginal coverage if the algorithm is symmetric (Vovk et al., 2005; Theorem 1 in [Barber et al., 2023](https://arxiv.org/pdf/2202.13415)). For regression, full CP over a grid of candidate y values is optional and limited to small test sets.

**In-sample scores in full CP.** Full CP scores every row with a model that saw that row; this is the definition, not leakage, and validity holds because all n + 1 scores are in-sample. The real risk is efficiency: TabPFNv2 and Mitra predict through a sharp attention vote over context rows (mean top attention weight 0.925 at layer 9 for TabPFNv2, per [Biloš et al., 2026](https://arxiv.org/pdf/2605.21288)), so in-sample scores may be near zero for every candidate label and sets may balloon. Pilot this in week 2. If it happens, score each augmented row by leaving it out of the augmented context (still symmetric, so still valid, but n + 1 passes per candidate label), or report full CP as an ablation and lead with jackknife+/CV+.

**4. Pipeline symmetry audit and fix (the novel piece).** The guarantees need one fixed algorithm that treats rows symmetrically. The backbones are row-invariant by architecture, but TabPFNv2 has a row signature, and the released packages wrap every backbone in context-fitted preprocessing and seeded ensembles over feature and class shuffles ([Biloš et al., 2026](https://arxiv.org/pdf/2605.21288)).

- **Audit:** re-run each prediction under R = 20 random row orders and report the largest change in probabilities, quantiles and set membership, separately for the bare backbone and the full package pipeline.
- **Rows:** feed rows in a canonical order (sort by a fixed hash of each row's values) and disable TabPFNv2's row signature, which also fixes floating-point reduction order.
- **Seeds:** reset the same ensemble seed for every leave-one-out, fold and augmented call, so each call runs the identical algorithm; disable random context subsampling.
- **Classes:** fix one global class-to-slot mapping from the full label set, so removing a rare-class row (jackknife+, CV+) or appending a candidate label (full CP) never re-indexes classes. Optionally use the One-vs-All wrapper, which Biloš et al. show makes all three models exactly class-invariant at no accuracy cost.
- **Folds:** use stratified CV+ folds and log any fold that removes every example of a class.

**Scores.** Classification: LAC, APS, RAPS. Regression: absolute residual, CQR on the TFM's predicted quantiles ([Romano et al., 2019](https://arxiv.org/abs/1905.03222)), and a CDF/HPD score from the TFM's predictive distribution.

**Cost in forward passes** (n = training rows, m = test points, |Y| = number of classes):

| Method | Forward passes per run |
| --- | --- |
| Split CP | 1 |
| CV+ | K |
| Jackknife+ | n |
| Full CP, classification | m × \|Y\| |
| Full CP, regression (grid of G values) | m × G |

## Experimental design

The design compares 4 conformal variants × 3 TFMs + 4 baselines over about 50 datasets and 5 sample sizes, with paired non-parametric tests.

| Component | Choice |
| --- | --- |
| Datasets | About 30 classification (≤ 10 classes) and 20 regression tasks from [TabArena](https://www.alphaxiv.org/abs/2506.16791.md) and TALENT; drop any listed in Real-TabPFN's training table |
| Sample sizes | Subsample training data to n ∈ {50, 100, 200, 500, 1000}; fixed held-out test set; 20 repeats (10 at n = 1000) |
| Miscoverage levels | α ∈ {0.05, 0.10, 0.20} |
| Foundation models | TabPFN-3 as primary (pretrained purely on synthetic data, so no pretraining leakage); TabPFN v2 (open release where the row signature can be disabled); TabICLv2; optionally Mitra |
| Conformal variants | Split (50/50 and 80/20), CV+ (K = 5, 10), jackknife+, full CP (classification) |
| Baselines | CatBoost and LightGBM with split, CV+ and jackknife+-after-bootstrap via MAPIE; Gaussian process for regression; TFM raw predictive quantiles with no conformal step |
| Coverage metrics | Marginal coverage; size-stratified coverage; L1-ERT conditional-coverage metric via the covmetrics package ([Braun et al., 2026](https://arxiv.org/pdf/2512.11779)) |
| Efficiency metrics | Mean set size, singleton rate, empty-set rate (classification); mean interval width and interval score (regression) |
| Cost metrics | Forward passes, GPU seconds, peak memory |
| Statistics | Wilcoxon signed-rank with Holm correction for pairwise claims; Friedman test plus a Multiple Comparison Matrix ([Ismail-Fawaz et al.](https://arxiv.org/pdf/2305.11921)); effect sizes with every p-value |

**Ablations:** canonical ordering on vs off; TFM ensemble size; K in CV+; score function; number of classes; label noise injected at 10% and 20%.

**Headline figure:** set size (or interval width) versus n for split vs full-data variants, with coverage shown on a second panel, so the crossover sample size is visible at a glance.

## Compute budget and timeline

Budget roughly 50-250 GPU-hours on one consumer or Colab-class GPU; the spread depends on seconds per forward pass, which a one-day pilot will pin down.

```latex
\text{GPU-hours}\approx\frac{\text{forward passes}\times\text{seconds per pass}}{3600}
```

Pass counts dominate: jackknife+ costs n passes per run and full CP costs m × |Y|. Keep the budget in range with three levers: run jackknife+ only for n ≤ 200 (where split CP hurts most), use CV+ (K = 10) at every n, and score full CP on about 50 test points per run. Example: jackknife+ at n ∈ {50, 100, 200} is 350 passes per repeat; × 10 repeats × 50 datasets × 2 models = 350,000 passes, or about 10-100 GPU-hours at 0.1-1 s per pass. Biloš et al. measured about 1 s for a cold single-query TabPFNv2 call on an H100; warm calls, batching and TabPFN-3 (reported up to 20x faster than TabPFN-2.5) should be quicker, so confirm in the pilot.

**Ten-week plan to submission**

1. Week 1: install TabPFN-3, TabPFN v2 and TabICLv2, reproduce split CP, implement CV+, run the timing pilot.
2. Week 2: implement jackknife+ and full CP, write unit tests on synthetic data where true coverage is known, run the symmetry audit on 5 datasets.
3. Weeks 3-4: full benchmark runs.
4. Week 5: ablations, statistical tests, figures.
5. Week 6: write the full draft, post the arXiv preprint, release code.
6. Weeks 7-8: a colleague reviews it as a hostile reviewer; revise against the checklist below.
7. Weeks 9-10: format in the IEEE template and submit.

## Target journals and strategy

Submit first to IEEE Access for speed; Frontiers in Artificial Intelligence is the fallback.

| Journal | Review model | Speed | Impact factor | Notes |
| --- | --- | --- | --- | --- |
| [IEEE Access](https://ieeeaccess.ieee.org/about/) | Binary accept/reject, no major-revision loop | 4-6 weeks submission to publication (official) | 3.6, JCR 2024 ([IEEE](https://open.ieee.org/publishing-options/ieee-access/)) | APC about US$2,000; third-party sites quote $1,950-$2,160, so confirm on the official APC page |
| [Frontiers in Artificial Intelligence](https://www.frontiersin.org/journals/1437) | Interactive peer review with revisions | Decision in about 77 days (Frontiers' figure) | Check the current JCR entry | APC applies on acceptance; confirm the current amount |

**What the binary model means for you:** IEEE Access does not iterate, so the first submission must already be complete: code link, all ablations, statistics and a limitations section. Frame the abstract's first sentence around the engineering contribution (reliable uncertainty for small-data decision systems), because scope mismatch is a common desk-rejection reason.

**Sequence:** arXiv preprint (week 6) → IEEE Access (week 9-10) → if rejected, revise using the reviewer feedback and send to Frontiers in AI within two weeks.

## Reviewer-proofing checklist

Tick each item before submission; each one answers an objection reviewers are likely to raise.

- [ ] **"This is just known CP on a known model."** Lead the introduction with the symmetry finding and canonical-ordering fix, the cost analysis and the decision guide, not with the benchmark.
- [ ] **"Jackknife+ only guarantees 1 − 2α."** State the guarantee honestly, report empirical coverage with binomial confidence bands, and pair it with full CP, which is exact at 1 − α under symmetry.
- [ ] **"Are guarantees valid given the TFM inference pipeline?"** Report audit numbers for the bare backbone versus the full package pipeline, show coverage with the fixes on and off, and cite Biloš et al. precisely: rows are architecturally invariant, columns and class labels are not.
- [ ] **"Benchmark contamination."** Use TabPFN-3 (synthetic-only pretraining), cross-check against Real-TabPFN's training list and state the exclusions.
- [ ] **"Only marginal coverage."** Report size-stratified coverage and L1-ERT; this directly answers the ESANN 2026 finding that TFMs have weak conditional coverage under split CP.
- [ ] **"Are the gains statistically real?"** Paired Wilcoxon with Holm correction, effect sizes and a Multiple Comparison Matrix.
- [ ] **"Small n only."** That is the point: show the crossover n where split CP catches up and say so plainly.
- [ ] **"Reproducibility."** Public code, fixed seeds, exact package versions, a run script per figure.
- [ ] **Related work complete.** Cite every paper in "The selected gap" table, and re-run the literature search the week you submit.

## Backup gap

If the primary idea is scooped, pivot to **weighted conformal prediction for tabular foundation models under covariate shift**; it reuses the same code base.

- **Evidence it is open:** the ESANN 2026 TFM uncertainty benchmark names evaluation under distribution shift as future work ([De Melo Costa et al.](https://arxiv.org/pdf/2605.28554)); BeyondArena shows TFMs lose their lead on non-IID splits ([Purucker et al., 2026](https://arxiv.org/abs/2606.30410)); TabPFN has been tested under covariate shift only for point prediction, not intervals ([Zhang et al., 2025](https://arxiv.org/pdf/2505.20003)).
- **Method:** weighted split CP and weighted CV+ ([Tibshirani et al., 2019](https://arxiv.org/pdf/1904.06019)), with the density ratio estimated by a TFM classifier separating training from test covariates, plus weight clipping ([Wang et al., 2026](https://arxiv.org/abs/2605.02072)).
- **Caveat:** this backup was screened with fewer searches than the primary; re-verify it thoroughly before committing.

## Sources

**Gap evidence (closest prior work)**

- [Huang et al., From predictions to confidence intervals: CP for in-context learning (AABI 2025)](https://www.alphaxiv.org/overview/2504.15722)
- [Mukherjee et al., Predictive inference is really free with in-context learning (ICLR 2025 workshop)](https://iclr.cc/virtual/2025/32877)
- [Deng et al., Optimizing in-context learning for efficient full conformal prediction (2025)](https://arxiv.org/pdf/2509.01840v3)
- [De Melo Costa et al., High Performance, Low Reliability (ESANN 2026)](https://arxiv.org/pdf/2605.28554)
- [Braun et al., Conditional coverage diagnostics for conformal prediction (ICML 2026)](https://arxiv.org/pdf/2512.11779)
- [Conformal prediction and conditional coverage for tabular foundation models (C-USIM, 2026)](https://arxiv.org/pdf/2609.34887)
- [Long et al., Valid for Free: conformal node classification with TFMs (2026)](https://arxiv.org/pdf/2610.08564)
- [Rundel et al., Interpretable machine learning for TabPFN (2024)](https://arxiv.org/abs/2403.10923v2)
- [Bilos et al., A mechanistic study of tabular foundation models (2026)](https://arxiv.org/pdf/2605.21288)
- [Johnson et al., On the uncertainty quantification ability of TFMs (2026)](https://arxiv.org/pdf/2606.01427)
- [Conformal prediction for TabPFN with missing data (OpenReview)](https://openreview.net/pdf?id=TnZcC7GXI5)

**Conformal theory**

- [Barber et al., Predictive inference with the jackknife+ (Annals of Statistics, 2021)](https://projecteuclid.org/journals/annals-of-statistics/volume-49/issue-1/Predictive-inference-with-the-jackknife/10.1214/20-AOS1965.pdf)
- [Barber et al., Conformal prediction beyond exchangeability (2023)](https://arxiv.org/pdf/2202.13415)
- [Romano, Sesia and Candes, Classification with valid and adaptive coverage (NeurIPS 2020)](https://arxiv.org/abs/2006.02544)
- [Romano, Patterson and Candes, Conformalized quantile regression (NeurIPS 2019)](https://arxiv.org/abs/1905.03222v1)
- [Tibshirani et al., Conformal prediction under covariate shift (2019)](https://arxiv.org/pdf/1904.06019)
- [Wang et al., Weight clipping for robust conformal inference (2026)](https://arxiv.org/abs/2605.02072)
- [Angelopoulos and Bates, A gentle introduction to conformal prediction](https://arxiv.org/pdf/2107.07511)

**Models and benchmarks**

- [Hollmann et al., Accurate predictions on small data with a tabular foundation model (Nature, 2025)](https://www.nature.com/articles/s41586-024-08328-6)
- [TabPFN-2.5 technical report (2025)](https://arxiv.org/pdf/2511.08667)
- [TabPFN-3 technical report (2026)](https://arxiv.org/abs/2605.13986) · [TabPFN-3 model card](https://huggingface.co/Prior-Labs/tabpfn_3)
- [Erickson et al., TabArena (NeurIPS 2025)](https://www.alphaxiv.org/abs/2506.16791.md)
- [Purucker et al., Beyond IID / BeyondArena (2026)](https://arxiv.org/abs/2606.30410)
- [Zhang et al., TabPFN: One model to rule them all? (2025)](https://arxiv.org/pdf/2505.20003)
- [Ismail-Fawaz et al., Multiple Comparison Matrix](https://arxiv.org/pdf/2305.11921)

**Journals**

- [IEEE Access: about the journal](https://ieeeaccess.ieee.org/about/) · [IEEE Access metrics](https://open.ieee.org/publishing-options/ieee-access/)
- [Frontiers in Artificial Intelligence](https://www.frontiersin.org/journals/1437)
