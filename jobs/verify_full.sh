#!/bin/bash
#SBATCH --job-name=ty-verify
#SBATCH --partition=smallspot
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=8:00:00
#SBATCH --output=logs/verify_%j.out
# Run the independent checker on the files as published: slim copies (no network tables) of every result file.
set -euo pipefail
cd ~/tony-yu
mkdir -p results_pub/eval results_pub/eval_long third_party
[ -e third_party/paper ] || ln -s ../paper third_party/paper
for f in results/eval/*.npz; do ./venv/bin/python src/slim.py "$f" "results_pub/eval/$(basename "$f")" > /dev/null; done
for f in results/eval_long/*.npz; do ./venv/bin/python src/slim.py "$f" "results_pub/eval_long/$(basename "$f")" > /dev/null; done
cp results/summary.json results_pub/summary.json
./venv/bin/python verify.py --results results_pub/eval --summary results_pub/summary.json --long results_pub/eval_long
