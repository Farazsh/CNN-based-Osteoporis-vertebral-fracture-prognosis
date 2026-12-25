set -eu
umask 077
bash nested_enc.sh
bash go nested_fresh.py nested_ft/train
bash go nested_gap_replay.py nested_ft/gap/replay
export OPENBLAS_NUM_THREADS=1
python3 nested_audit.py
python3 nested_comparison.py
