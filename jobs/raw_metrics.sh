#!/bin/bash
#SBATCH --job-name=ty-raw
#SBATCH --partition=smallspot
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --array=0-8%10
#SBATCH --output=logs/raw_%A_%a.out
# Raw-network metrics of all 10 checkpoints of one run per task.
set -euo pipefail
cd ~/tony-yu
ARMS=(vanilla azal a0gb)
arm=${ARMS[$((SLURM_ARRAY_TASK_ID / 3))]}; seed=$((SLURM_ARRAY_TASK_ID % 3))
mkdir -p results/raw
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
./venv/bin/python src/raw_metrics.py --paper-src paper --oracle data/chomp_9x10.npz \
  --out results/raw/${arm}_s${seed}.npz runs/$arm/seed_$seed/model_{0,1,2,3,4,5,6,7,8,9}.pt
