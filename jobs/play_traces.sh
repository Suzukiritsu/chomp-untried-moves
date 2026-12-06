#!/bin/bash
#SBATCH --job-name=ty-play
#SBATCH --partition=smallspot
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --output=logs/play_%A_%a.out
# The paper's trace games (play.py protocol: most-visited move, root noise) by the final network of one run per task.
# Usage: sbatch --array=0-11 jobs/play_traces.sh vanilla azal a0gb parentq   (3 seeds per arm, task = 3*arm + seed)
#        sbatch --array=0 jobs/play_traces.sh vanilla800 --seeds 0
set -euo pipefail
cd ~/tony-yu
SEEDS=(0 1 2); ARMS=()
while [ $# -gt 0 ]; do
  if [ "$1" = "--seeds" ]; then shift; SEEDS=($1); else ARMS+=("$1"); fi; shift
done
n=${#SEEDS[@]}
arm=${ARMS[$((SLURM_ARRAY_TASK_ID / n))]}; seed=${SEEDS[$((SLURM_ARRAY_TASK_ID % n))]}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "play $arm seed $seed start $(date -Is)"
./venv/bin/python src/play_traces.py play --run runs/$arm/seed_$seed --games ${GAMES:-100} \
  --out results/play_traces/${arm}_s${seed}.npz
echo "end $(date -Is)"
