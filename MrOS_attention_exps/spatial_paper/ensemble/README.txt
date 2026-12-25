Frozen BYOL Layer 3 | 4 outer folds x 3 seeds x 7 architectures. All 336 original checkpoints reproduced exactly on validation predictions.
Free = anchored cross-attention. Heads = two-head anchored. Image = image-only attention. MIL = image attention plus linear clinical term.
Standard = conventional cross-attention. TwoImage and TwoStandard use two heads.
AUC = 10-year binary AUROC on MrOS-CNN (2549). C = Harrell concordance on MrOS-Full (3654, 92 events). Both in percent except Inner raw fractions.
Summary averages seeds per fold then folds. SD is sample SD across four fold means. Seed_SD averages within-fold SD. Wins counts improved folds.
E = median of 3 inner best AUROC epochs per model, seed and outer fold. Single uses E. Fixed20 uses epoch 20. Last uses ceil(1.5E).
Wide averages Cox log risks over [round(2E/3),ceil(1.5E)]. Centered uses [round(.75E),ceil(1.25E)]. Start at least 1.
Trailing averages [round(.5E),E]. Late averages [E,ceil(1.5E)]. All endpoints inclusive.
InnerChoice maximizes mean inner AUROC over those four windows using common E. Ties favor first listed. No outer tuning.
SWA averages weights over Wide with original constant AdamW LR. EMA80 and EMA90 start at first Wide checkpoint with decay .8 and .9 per epoch.
Intervals use 2000 paired participant resamples within fold with fixed predictions and equal seed and fold weights. No multiplicity correction.
Delta in percentage points relative to Single within architecture unless indicated. Exploratory analysis after previous development on these folds.
Replay with bash ensemble.sh from spatial_paper. Epoch checkpoints, predictions, logs and selection details under ensemble/outer*/model_seed/.