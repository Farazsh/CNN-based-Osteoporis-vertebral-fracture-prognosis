# MrOS multimodal vertebral fracture prognosis

This branch reproduces the post-PCA attention experiments. The primary LMDA result is the locked ten-seed outer-fold replication. Earlier directories cover the pilots, exploratory ablations, nested validation, checkpoint averaging, and the development of residual clinical conditioning.

## Environment

The original training environment used Linux, Python 3.10, PyTorch 2.9.1 with CUDA 12.8, MONAI 0.9.0, NumPy 1.26.4 and nibabel 4.0.2. The launchers use four visible CUDA GPUs, one per fold. Set up separate environments for CUDA training and analysis. Cache extraction can use one GPU. Budget sufficient space for the patch tensor, cached tokens and checkpoints. The ten-seed Cox branch alone used over 20 GB.

From the repository root, using Python 3.10 and 3.12:

```bash
python3.10 -m venv .venv-train
.venv-train/bin/python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
.venv-train/bin/python -m pip install -r MrOS_attention_exps/requirements-training.txt
python3.12 -m venv .venv-analysis
source .venv-analysis/bin/activate
python3 -m pip install -r MrOS_attention_exps/requirements-analysis.txt
export TORCH_PY="$PWD/.venv-train/bin/python"
"$TORCH_PY" -c 'import torch; print(torch.__version__, torch.cuda.device_count())'
```

The analysis scripts use `python3` on PATH. The GPU launchers use `TORCH_PY`. The hierarchy launcher uses tmux. The HPO supervisors use the Linux utilities flock and setsid. Install a LaTeX toolchain to compile manuscript sources.

## Authorized inputs and preparation

| Input | Requirements |
|---|---|
| Baseline label manifest | The v8 semicolon-delimited `MrOs_Label_2024_clinical_censored_FAANYSPN_SQ1_10years_splitv8_testsplit0.csv` in original patch order. |
| Extended labels | Place `<base label stem>_baseline_extended.csv` beside the base manifest, in identical order. The extension supplies the ten fields listed below. |
| CT patches | Preprocessed L1/L2 NIfTI patches matching `Filename` in the manifest. Each array is clipped to −100–1000 HU, scaled to 0–1 and resampled to 47³. |
| BYOL weights | The original 3D SE-ResNet-50 checkpoint with online encoder weights under `backbone.`. The original file was `0_rtn_ckpt_epoch=99_step=98.00_v2.ckpt`. |
| Historical cohort membership | Authorized `figures_en/oof.csv` from the study or an equivalent manifest with `SubjectID,Dataset,IF10SQ1,TimeToFrax,cnn`. The `cnn` flags must preserve the exact historical 2,549-patient subset. |
| Historical binary encoder comparison | The four seed-3468059 fold checkpoints, corresponding split CSVs and original sigmoid predictions. The split CSV naming convention is in `extract_finetuned.py`. Required for historical binary encoder comparisons. |
| Mortality and original split audit | Set `MROS_EFAUG21` to the authorized EFAUG21 SAS file and `MROS_SPLIT_JSON` to the v8 split manifest for the legacy calibration, competing-risk and split-audit scripts. |

The clinical fields are `GIAGE1 HWBMI XMMAXSQ FFHIP_EVER FFWST_EVER MHDIAB CARDIAC_ANY MUMEDOST TUDRPRWK TURSMOKE`. They represent age, BMI, baseline vertebral grade, hip history, wrist or forearm history, diabetes, cardiac disease, osteoporosis medication, weekly drinks and smoking. Study-specific derivation of the extended label file and the exact binary eligibility labels are controlled inputs. Obtain them alongside the study data. A strict follow-up rule changes historical binary eligibility for eight people.

```bash
export MROS_LABELS=/absolute/path/to/base_labels.csv
export MROS_BYOL_CHECKPOINT=/absolute/path/to/byol.ckpt
export MROS_DATA_DIR=/absolute/path/to/MrOs_dataset
PATCH_DIR="$MROS_DATA_DIR/patches_arbitary_sized"
MEMBERSHIP=/absolute/path/to/authorized/oof.csv

python3 MrOS_attention_exps/prepare_inputs.py --check-only \
  --labels "$MROS_LABELS" --patches "$PATCH_DIR" \
  --membership "$MEMBERSHIP" --checkpoint "$MROS_BYOL_CHECKPOINT"
python3 MrOS_attention_exps/prepare_inputs.py \
  --labels "$MROS_LABELS" --patches "$PATCH_DIR" \
  --membership "$MEMBERSHIP" --checkpoint "$MROS_BYOL_CHECKPOINT"
```

Use a fresh output directory for initial cache extraction. Preparation writes the participant membership, ordered pooled and spatial caches and Cox patch tensor under `survival_outputs/`. The check validates patch order, fold counts, event labels and binary membership. The original population has 7,155 patch rows, 3,654 people with positive follow-up and 92 observed events. Outer folds 0–3 contain 910, 913, 908 and 923 people. Follow-up is capped at 3,653 days.

## Reproduce the primary result

After preparing the inputs, the primary replay uses its committed `spatial_paper/ten/plan.json`. This fixes the original ten seeds, image schedules, adaptation profiles and bootstrap seed. Earlier exploratory runs are unnecessary for this replay.

```bash
cd MrOS_attention_exps/spatial_paper
bash ten/reproduce.sh --resume
```

With `--resume`, the script trains any missing encoder or attention jobs before evaluating. Existing completed runs are reused. With no flag it evaluates saved predictions only. The output workbook is `ten/out/Ten_seed_results.xlsx`. Tables and plots for the manuscript are written to `../LMDA2027_ten_seed/`. See [the replay README](spatial_paper/ten/README.md) and [analysis protocol](spatial_paper/ten/protocol.md).

The network pools masked spatial CT tokens using attention. Training uses full Efron Cox risk sets, with fold-specific clinical imputation and image standardization. The proposed model starts from an independently trained image-only path and adds a direct clinical score and a profile-dependent query correction. Clinical profile dropout masks both pathways together and a Jensen–Shannon penalty stabilizes the attention map. The experiment evaluates matched continued-image, direct-only, query-only and unregularized controls with frozen BYOL and outer-training-only Cox encoders.

The primary analysis averages scores across checkpoints, then across ten seeds per held-out patient, and pools the four folds. It computes five- and ten-year time-dependent AUC and AUPRC, and Harrell’s C. Five thousand paired participant bootstrap draws produce conditional intervals. Separate one-sided paired t-tests compare ten matched seed-level fold means with Holm adjustment. See the workbook for historical binary AUROC/AUPRC, fold variation and score scale checks. Earlier studies on these folds informed the design, so the results are development-cohort estimates. Hardware and library differences can change numerical results.

## Reproduce the development sequence

Run commands in the directory shown. The intermediate outputs are chained in this order.

| Stage | Directory | Entry points and dependencies |
|---|---|---|
| Fixed and outer-stopped pilots | Repo root | Run `pilot_train.py FOLD` and `pilot_early.py FOLD` with CUDA Python on folds 0–3. Run `python3 pilot_score.py` and `python3 pilot_early_score.py` to aggregate. |
| Frozen attention search and importance | Repo root | `bash run_attention_hpo.sh`. Run `clinical_importance.py FOLD` for each fold with CUDA Python, then `python3 importance_report.py`. |
| Binary-fine-tuned comparisons | Repo root | Supply the seed-3468059 split files and weights. Set `MROS_BINARY_CHECKPOINT_DIR` to the parent of the dated experiment folder. Run `extract_finetuned.py FOLD` for all folds, then `bash run_finetuned_attention.sh`, `bash run_finetuned_hpo.sh`, and `python3 compare_attention_hpo.py`. |
| Cox encoder and fusion search | Repo root | `bash run_cox_encoders.sh`, `bash run_cox_attention_hpo.sh`, then `python3 cox_attention_report.py`. |
| Hierarchical multiscale ablations | `MrOS_attention_exps` | `bash launch.sh`, `bash extras.sh`, `bash diagnostics.sh`, then `python3 workbook.py`. See [hierarchy notes](README.txt). |
| Matched conditioning controls | `conditioning`, then `conditioning_cox` | `bash run.sh` and `bash diagnose.sh`. Run the directory’s `monitor.py`, `compare.py`, and `report.py`. For Cox also run `prep.py` before `report.py`. Run `factorial.py FOLD` on all four GPUs for the frozen encoder bridge, then rebuild the Cox report. See [Cox notes](conditioning_cox/README.txt). |
| Spatial study and checkpoint replay | `spatial_paper` | `bash reproduce.sh` then `bash ensemble.sh`. The legacy benchmark workbook uses historical binary encoder predictions and the clinical/QCT RSF comparator. Generate the latter via `python3 run_rsf_ablation.py` at repo root with its original clinical/QCT columns available. Mortality and split inputs are required for the legacy survival reports. |
| Fresh nested comparisons | `spatial_paper` | `bash fresh.sh` followed by `bash nested_all.sh`. Inspect the summary workbooks. Use `bash go gap_replay.py fresh/gap/replay` then `python3 gap_report.py` for the training gap. Use `bash go failure_replay.py fresh/errors/replay` then `python3 failure.py` for the miss audit. |
| Cross-fitted offsets and staged residual training | `spatial_paper` | `bash residual/reproduce.sh` after the fresh and nested runs. See [residual notes](spatial_paper/residual/README.txt). |
| Locked ten-seed reporting | `spatial_paper` | `bash ten/reproduce.sh --resume`. Rebuilding the locked plan with `design.py` would draw new seeds. Use the committed plan for this replication. |

Outputs are local to the worktree. Keep labels, risk predictions, checkpoint files and caches in the authorized study environment. For result interpretation, the archived workbooks distinguish binary-subset discrimination, full-cohort survival metrics, subject bootstrap intervals and variation over refits.
