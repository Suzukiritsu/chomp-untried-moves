#!/bin/bash
#SBATCH --job-name=ty-rawpq
#SBATCH --partition=smallspot
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --array=0-2
#SBATCH --output=logs/rawpq_%A_%a.out
set -euo pipefail
cd ~/tony-yu
s=$SLURM_ARRAY_TASK_ID
mkdir -p results/raw
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
./venv/bin/python src/raw_metrics.py --paper-src paper --oracle data/chomp_9x10.npz \
  --out results/raw/parentq_s${s}.npz runs/parentq/seed_$s/model_{0,1,2,3,4,5,6,7,8,9}.pt
