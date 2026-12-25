set -eu
umask 077
bash go fresh.py fresh/train
export OPENBLAS_NUM_THREADS=1
python3 fresh_audit.py
python3 fresh_report.py
