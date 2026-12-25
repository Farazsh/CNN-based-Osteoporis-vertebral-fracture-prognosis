Fresh inner HPO on frozen BYOL SE-ResNet50 layer 3 tokens. Free denotes anchored patient-specific attention with a direct clinical term.
Image uses a participant-independent query and no clinical score. This contrast includes direct clinical effects and attention conditioning.
Four outer folds. Each of three remaining folds serves once as inner validation, with two for training. Grouped by participant.
Twelve fresh candidates shared between models and folds. Randomized balanced levels with generator seed 41127. See Grid.
Training-only imputation and standardization. Cox objective, AdamW, full batch, gradient norm cap 1, 100 epochs maximum, patience 12.
Each model and outer fold selects one candidate by mean peak inner AUROC across 3 folds x seeds 42, 123, 2026. Earliest trial wins ties.
Selection targets peak AUROC. Wide averaging is fixed for outer refits and was not optimized on inner predictions.
E per seed is the median peak epoch of the selected trial across three inner folds. Refit from scratch on all three development folds.
Mean Cox log risk from max(1, round(2E/3)) through ceil(1.5E), inclusive. Outer outcomes used for final evaluation only in this run.
Previous uses the earlier exploratory settings with nested epoch selection and the identical wide rule. It is a historical comparator.
AUROC on 2549 MrOS-CNN participants. Harrell C on 3654 MrOS-Full participants with 92 events. All scores in percent.
Mean across seeds within fold, then mean and sample SD across four folds. Outer folder names use zero-based indices.
Paired 95% percentile intervals from 2000 participant bootstraps within folds. Seeds share resamples. Conditional on fitted predictions.
This development cohort informed the original architecture and averaging strategy. These results do not replace independent testing.
Use bash fresh.sh from spatial_paper. Each run folder contains epochs.csv and trajectory.pt. State index 0 is epoch 1.
Outer scores.npz contains participant-level predictions and the checkpoint window. locked.json records selections before outer refitting.