set -e
export OPENBLAS_NUM_THREADS=1
python3 inneraudit.py
python3 paired.py
grep 'Frozen Inner' benchmark.csv
