#!/bin/bash
#SBATCH --job-name=ty-eval
#SBATCH --partition=smallspot
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --array=0-35%10
#SBATCH --output=logs/eval_%A_%a.out
# Final checkpoints (model_9) of 9 runs x 4 shards of the N-positions; budgets up to 400.
set -euo pipefail
cd ~/tony-yu
ARMS=(vanilla azal a0gb)
run=$((SLURM_ARRAY_TASK_ID / 4)); shard=$((SLURM_ARRAY_TASK_ID % 4))
arm=${ARMS[$((run / 3))]}; seed=$((run % 3))
mkdir -p results/eval_shards
out=results/eval_shards/${arm}_s${seed}_it9.shard${shard}.npz
[ -f "$out" ] && { echo "exists $out"; exit 0; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
./venv/bin/python src/evaluate.py --paper-src paper --oracle data/chomp_9x10.npz \
  --checkpoint runs/$arm/seed_$seed/model_9.pt --budgets 25,50,100,200,400 --shard $shard/4 --out $out.tmp.npz
mv $out.tmp.npz $out
