#!/bin/bash
#SBATCH --job-name=ty-evt2
#SBATCH --partition=smallspot
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=36:00:00
#SBATCH --requeue
#SBATCH --output=logs/evt2_%A_%a.out
# One scoring task per line of $TASKS: checkpoint first-play C budgets positions shard output (64 roots per batch).
set -euo pipefail
cd ~/tony-yu
line=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASKS")
read -r ckpt rule cc budgets positions shard out <<< "$line"
[ -f "$out" ] && { echo "exists $out"; exit 0; }
mkdir -p "$(dirname "$out")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
./venv/bin/python src/evaluate.py --paper-src paper --oracle data/chomp_9x10.npz --checkpoint "$ckpt" \
  --first-play "$rule" --C "$cc" --budgets "$budgets" --positions "$positions" --shard "$shard" --batch 64 \
  --out "$out.tmp.npz"
mv "$out.tmp.npz" "$out"
