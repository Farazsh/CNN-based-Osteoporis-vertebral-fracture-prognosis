Residual clinical conditioning study | MrOS development folds
Summary and per-fold AUROC, C, Uno and gaps use percent or percentage points. IBS and JS are unscaled. Lower IBS is better.
Frozen = pretrained BYOL. Cox = BYOL then all stages trained for ten Cox epochs only on the relevant training subset. Both use Layer 3 features.
Ten split-specific Cox encoders are reused from nested_ft and four additional single-fold encoders were trained for cross-fitting.
Stage I image baseline and original Anchored control reuse fresh and nested_ft nested runs. Novel model codes are listed in descriptions.csv.
Four outer folds, three inner folds, seeds 42/123/2026. A participant contributes to only one outer assessment. Prior development used the same cohort.
AUROC uses the 2,549 binary participants, survival metrics the 3,654 full participants with 92 observed events. Early censoring is not a negative label.
Training scores evaluate the fitted pipeline on development participants, even when cross-fitted training offsets were used to fit the clinical branch.
Fold scores average the three seed metrics. Summary SD is the sample SD of four fold means. Gaps are training minus assessment.
Image teachers in outer refits reuse the 12-trial image search. Inner teachers tune profiles 0,1,3 with centers 6/10/14/20 on the two training folds only.
A-series residuals fit Cox with cross-fitted image offsets. To predict an inner training fold, use the other training fold's fixed profile 0, center 10.
To predict an outer training fold, use the image teacher tuned on its two other folds. Center and scale via training predictions to the current teacher scale.
A1/A2 use ridge or proximal elastic net, penalty .05/.5/5, centers 2/4/8/16. R0 uses ridge without images. A2 uses equal L1/L2 weighting.
A3–A5 use 4/8/16 hidden units, .1/.3/.45 dropout and .003/.01/.003 LR by profile. A4 bounds .25/.5/1. A5 gates by clinical inputs and score.
D and B use a fitted image offset. D adds a linear correction. B1 perturbs the learned query and B2 adds a learned residual readout. q removes the direct term.
B3 freezes projection and coordinates. B4 updates the full attention pathway. B5 penalizes centered image-score drift. The CT encoder remains fixed in Stage II.
Stage II starts from wide teacher predictions plus the difference between updated and original median-epoch scores. Zero-initialized corrections preserve baseline.
B profiles pair clinical LR .001/.003/.01 with image LR .00001/.0001/.0003. Four-dimensional per-variable embeddings, one residual query, AdamW WD .05.
R3 pilot duplicated nominal LR profiles. R3x uses .5/1/1.5 times teacher LR and centers 6/12/18/24. Bshort uses 1/2/3/4. Others use 3/6/9/12.
Selected centers maximize mean inner wide AUROC over three folds and three seeds. Wide averages epochs max(1, round(2E/3)) through ceil(1.5E).
C series fixes B4 profile and center. C0 is the matched continuation. Continue has independent tuning. B4 is the unregularized control.
C1 adds .5 image Cox, C2 centered prediction drift, C3 JS to the frozen image map. C4/C7 randomly remove the profile with probability .25/.50.
C5 drops individual variables with probability .20. C6 combines C7 and unit-weight JS. C7d keeps the direct correction only. C7q keeps query only.
Cox branch P3 directories contain the Phase 5 prerequisite refits. All Cox model comparisons belong to the Phase 5 shortlist.
Selection sensitivity chooses among B4/C0/C4/C6/C7/C7d/C7q by mean inner AUROC within outer fold, post hoc. No new fits. C6 was highlighted after outer review.
Paired differences are first minus reference. Percentile intervals from 2,000 fold-stratified participant resamples, shared across models and seeds.
Conditional on trained predictions. No adjustment for multiple comparisons, adaptive model development, or retraining variability.
Uno truncation is 3653 days. Integrated Brier uses 31 times from year 1 to 10. Training Breslow hazard yields predicted net risk.
Calibration is mean across folds by within-fold prediction quintile (0 = whole fold). KM is net risk. AJ treats death as competing, for context.
Screening averages seed percentiles, reranks within the full fold and screens the top x percent. Net = recovered minus lost versus Image among 92 events.
Subgroups summarize concordant pairs over comparable binary pairs within folds. QCT uses training median QSVTTBMD. Participants with missing values omitted.
Permutation costs are original minus perturbed performance over eight paired profile shuffles within fold. Query-only perturbation keeps direct scores unchanged.
Map agreement is the percentage sharing the top token across seed pairs. JS is Jensen-Shannon divergence. Image map is the median checkpoint.
No causal interpretation or anatomical validation. Site and pretraining overlap remain possible. No independent test was available.
Run from spatial_paper via bash residual/reproduce.sh. Original fresh, nested_ft, feature caches, data and local virtual environment are dependencies.
Individual-level predictions and model files remain in restricted model directories. Aggregate workbook contains no participant IDs.
