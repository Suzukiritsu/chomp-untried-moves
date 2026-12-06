#!/bin/bash
#SBATCH --job-name=ty-mergeall
#SBATCH --partition=smallspot
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=4:00:00
#SBATCH --requeue
#SBATCH --output=logs/mergeall_%j.out
# Merge every stem whose 4 shards are present, then summarize all merged files.
set -euo pipefail
cd ~/tony-yu
mkdir -p results/eval
for f in results/eval_shards/*.shard0.npz; do
  stem=$(basename "$f" .shard0.npz)
  parts=(results/eval_shards/$stem.shard{0,1,2,3}.npz)
  ok=1; for p in "${parts[@]}"; do [ -f "$p" ] || ok=0; done
  [ $ok = 1 ] && ./venv/bin/python src/merge_shards.py results/eval/$stem.npz "${parts[@]}"
done
./venv/bin/python src/summarize.py data/chomp_9x10.npz results/summary.json results/eval/*.npz
