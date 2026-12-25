MrOS frozen BYOL hierarchy | 22 December 2026

Open MrOS_attention_results.xlsx. Checkpoints is a filterable table with one row per selected fold checkpoint. Link columns expect this folder structure. Sort val_auc for binary discrimination, val_c for Harrell concordance, or use Configurations to compare four-fold means. Matched mean SD is the primary ablation. The Notes tab explains denominators and selection. There is no independent test evaluation.

Folders
search/H00–H31 contain the hierarchical search. H17 supplied shared settings. H17 and matched/A11_seed42 repeat the same model.
matched/A01_seed42 through A11_seed2026 contain controlled comparisons, three seeds per architecture.
competitors contains separate 16-trial searches for A06 and A03 using seed 42. Do not compare their optimized maxima as if they were three-seed results.
sensitivity contains the supplementary clinical-only learning-rate check, with learning rate 0.03. A01 approached the 100-epoch cap with the common settings. Treat its original result cautiously.
analysis contains A11 permutation and attention diagnostics. The spatial and scale plots summarize the 3499 paired men, averaged over validation folds weighted by cohort size and over seeds. The attention tensors in maps*.npz are group means by fold and seed. Attention is descriptive.

Every configuration has config.json, learning_curves.png, checkpoints.csv and robustness.csv. Each fold has epochs.csv, best.pt, metrics.json and validation.npz. The latter contains participant identifiers and must stay private. L1 and L2 simulated predictions for single-vertebra participants are unchanged placeholders. The robustness summary uses only complete pairs for simulations. Keep all participant-level data in the study environment.

Reproducibility
The scripts use the existing ../survival_outputs/ frozen spatial caches (attention_pilot and attention_hpo), extracted_features metadata, extended v8 labels and figures_en/oof.csv cohort membership. Training uses the project Torch environment named in workers.sh. CPU dependencies are specified in env.sh. Run in an empty sibling folder with copies of the scripts and search/H00/config.json (initial reference). Run bash launch.sh for training. bash extras.sh and bash diagnostics.sh run follow-up checks. With source env.sh, run python3 audit.py and python3 charts.py after main training, then python3 interpret.py and python3 workbook.py after diagnostics. Existing result folders are reused. STOP marks the end of worker processing. Monitoring logs are under logs/.
