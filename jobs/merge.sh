#!/bin/bash
#SBATCH --job-name=ty-merge
#SBATCH --partition=smallspot
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=4:00:00
#SBATCH --requeue
#SBATCH --output=logs/merge_%j.out
# Merge the 4 shards of each final checkpoint and write results/summary.json.
set -euo pipefail
cd ~/tony-yu
mkdir -p results/eval
for arm in vanilla azal a0gb; do for s in 0 1 2; do
  stem=${arm}_s${s}_it9
  ./venv/bin/python src/merge_shards.py results/eval/$stem.npz results/eval_shards/$stem.shard{0,1,2,3}.npz
done; done
./venv/bin/python src/summarize.py data/chomp_9x10.npz results/summary.json results/eval/*.npz
