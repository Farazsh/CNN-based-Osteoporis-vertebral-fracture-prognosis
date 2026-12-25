set -eu
umask 077
bash go ensemble_run.py ensemble/train
bash go ensemble_eval.py ensemble/eval
export OPENBLAS_NUM_THREADS=1
python3 ensemble_ci.py
python3 ensemble_report.py
