#!/bin/bash
#SBATCH --job-name=ty-evt
#SBATCH --partition=smallspot
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --output=logs/evt_%A_%a.out
# One scoring task per array index, read from the task file $TASKS:
# checkpoint first-play budgets positions shard output
set -euo pipefail
cd ~/tony-yu
line=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASKS")
read -r ckpt rule budgets positions shard out <<< "$line"
[ -f "$out" ] && { echo "exists $out"; exit 0; }
mkdir -p "$(dirname "$out")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
./venv/bin/python src/evaluate.py --paper-src paper --oracle data/chomp_9x10.npz --checkpoint "$ckpt" \
  --first-play "$rule" --budgets "$budgets" --positions "$positions" --shard "$shard" --out "$out.tmp.npz"
mv "$out.tmp.npz" "$out"
