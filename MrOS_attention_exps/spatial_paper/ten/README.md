# LMDA outer-fold replication

Read protocol.md and plan.json for the locked analysis and random seeds. design.py drew the ten distinct ten-digit numbers with Python SystemRandom and froze the schedules from the original run. Reuse plan.json to reproduce these seeds. No inner training or search is run.

From MrOS_attention_exps/spatial_paper, run bash ten/reproduce.sh to recompute statistics, the workbook and LaTeX tables from stored predictions. Add --resume to first train any missing configurations using GPUs 0 to 3, one per fold. Completed jobs are skipped. Use the authorized inputs and environment described in ../../README.md. Set TORCH_PY to the absolute path of the CUDA environment Python. Analysis uses python3 on PATH. Floating point replay across hardware can differ.

## Files
- out/Ten_seed_results.xlsx and matching CSVs give all scores, seeds, schedules and contrasts. The Overview tab defines the columns. The proposed model is C6. The test fold is indexed from 0 to 3. All other folds train, with no validation in this repetition.
- Frozen and Cox store fold and seed directories. Each model has a checkpoint trajectory (.pt), training curve (.csv), and predictions (.npz). The encoder subfolder stores the ten-epoch encoder, loss history and extracted layer 3 tokens for each fine-tuned fit. The six heads share the same encoder within fold and seed.
- The checkpoint windows are fixed before fitting. A subset of earlier runs had seed-specific window centers. We used the median previous center within each fold to define one image schedule shared by new seeds. The training scripts save predictions for fixed checkpoints without choosing among them on the test data.
- The oof arrays and individual run outputs contain restricted participant data. Keep these local. Share only aggregate outputs after appropriate review. The paired bootstrap arrays store the observed score at index 0 and resamples at indices 1 through 5000.
- The updated manuscript is in ../LMDA2027_ten_seed relative to spatial_paper. paper.py updates the table, plot and supplement. The narrative in main.tex requires manual review if any inputs change.

## Interpretation
One model fit per held-out participant contributes to each seed. The survival metrics are on MrOS-Full. The historical MrOS-CNN binary subset differs from a strict follow-up rule for eight people. Binary eligibility shows the effect of replacing the inclusion rule at evaluation. Independent validation remains necessary because earlier analyses on the same splits influenced model development. Check the original endpoint derivation before clinical interpretation.
