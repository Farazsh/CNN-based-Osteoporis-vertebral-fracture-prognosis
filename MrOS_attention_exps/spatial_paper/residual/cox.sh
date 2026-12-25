set -eu
bash residual/run fit Cox P3 A1 A4 D B1 B4 Continue
bash residual/run fit Cox P5 C0 C4 C6 C7 C7d C7q
bash residual/run replay Cox final
