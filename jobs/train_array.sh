#!/bin/bash
#SBATCH --job-name=ty-train
#SBATCH --partition=smallspot
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=48:00:00
#SBATCH --requeue
#SBATCH --array=0-8
#SBATCH --output=logs/train_%A_%a.out
# 9 runs: variant = vanilla, azal, a0gb (task id // 3); seed = 0, 1, 2 (task id % 3). One core each.
set -euo pipefail
cd ~/tony-yu
VARIANTS=(vanilla azal a0gb)
v=${VARIANTS[$((SLURM_ARRAY_TASK_ID / 3))]}
s=$((SLURM_ARRAY_TASK_ID % 3))
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "task $SLURM_ARRAY_TASK_ID variant $v seed $s host $(hostname) start $(date -Is)"
./venv/bin/python src/train.py --paper-src paper --oracle data/chomp_9x10.npz --variant $v --seed $s --out runs/$v/seed_$s
echo "end $(date -Is)"
