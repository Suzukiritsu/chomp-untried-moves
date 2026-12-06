#!/bin/bash
#SBATCH --job-name=ty-long
#SBATCH --partition=smallspot
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --array=0-8%10
#SBATCH --output=logs/long_%A_%a.out
# Final checkpoints of 9 runs on a fixed sample of 5,000 single-winning-move positions; budgets up to 1600.
set -euo pipefail
cd ~/tony-yu
ARMS=(vanilla azal a0gb)
arm=${ARMS[$((SLURM_ARRAY_TASK_ID / 3))]}; seed=$((SLURM_ARRAY_TASK_ID % 3))
mkdir -p results/eval_long
out=results/eval_long/${arm}_s${seed}_it9_long.npz
[ -f "$out" ] && { echo "exists $out"; exit 0; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
./venv/bin/python src/evaluate.py --paper-src paper --oracle data/chomp_9x10.npz \
  --checkpoint runs/$arm/seed_$seed/model_9.pt --budgets 25,50,100,200,400,800,1600 \
  --positions data/sample_w1_5000.npy --out $out.tmp.npz
mv $out.tmp.npz $out
