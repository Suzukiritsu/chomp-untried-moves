#!/bin/bash
#SBATCH --job-name=ty-pq
#SBATCH --partition=smallspot
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=48:00:00
#SBATCH --requeue
#SBATCH --output=logs/trainpq_%A_%a.out
# Fourth arm: vanilla, but an untried move gets the parent's value in the search. Seed = array index.
set -euo pipefail
cd ~/tony-yu
s=$SLURM_ARRAY_TASK_ID
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "parentq seed $s host $(hostname) start $(date -Is)"
./venv/bin/python src/train.py --paper-src paper --oracle data/chomp_9x10.npz --variant vanilla --first-play parent \
  --seed $s --out runs/parentq/seed_$s
echo "end $(date -Is)"
