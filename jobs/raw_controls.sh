#!/bin/bash
#SBATCH --job-name=ty-rawc
#SBATCH --partition=smallspot
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --array=0-7
#SBATCH --output=logs/rawc_%A_%a.out
set -euo pipefail
cd ~/tony-yu
i=$SLURM_ARRAY_TASK_ID
case $i in
  0|1|2) arm=draw; s=$i; C=2 ;;
  3|4|5) arm=c4; s=$((i-3)); C=4 ;;
  6) arm=vanilla800; s=0; C=2 ;;
  7) arm=parentq800; s=0; C=2 ;;
esac
mkdir -p results/raw
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
./venv/bin/python src/raw_metrics.py --paper-src paper --oracle data/chomp_9x10.npz --C $C \
  --out results/raw/${arm}_s${s}.npz runs/$arm/seed_$s/model_{0,1,2,3,4,5,6,7,8,9}.pt
