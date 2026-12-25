set -eu
umask 077
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p nested_ft/enc
train_split() {
 local i=$1
 shift
 for pair in "$@"; do
  if [[ ! -s nested_ft/enc/$pair/done.json ]]; then
   CUDA_VISIBLE_DEVICES=$i "${TORCH_PY:-python3}" -u nested_encoder.py "$pair" >nested_ft/enc/$pair.log 2>&1
  fi
 done
}
train_split 0 012 01 23 & a=$!
train_split 1 013 02 13 & b=$!
train_split 2 023 03 & c=$!
train_split 3 123 12 & d=$!
wait "$a";wait "$b";wait "$c";wait "$d"
