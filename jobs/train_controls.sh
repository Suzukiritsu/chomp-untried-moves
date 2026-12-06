#!/bin/bash
#SBATCH --job-name=ty-ctrl
#SBATCH --partition=smallspot
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=72:00:00
#SBATCH --requeue
#SBATCH --array=0-7
#SBATCH --output=logs/ctrl_%A_%a.out
# Controls (5 Dec, after the first results): untried move = draw (0-2), vanilla with C = 4 (3-5), and the search budget
# at 800 simulations for vanilla (6) and for the parent-value arm (7), seed 0.
set -euo pipefail
cd ~/tony-yu
i=$SLURM_ARRAY_TASK_ID
A="--paper-src paper --oracle data/chomp_9x10.npz --variant vanilla"
case $i in
  0|1|2) s=$i; X="--first-play draw"; out=runs/draw/seed_$s ;;
  3|4|5) s=$((i-3)); X="--C 4"; out=runs/c4/seed_$s ;;
  6) s=0; X="--searches 800"; out=runs/vanilla800/seed_0 ;;
  7) s=0; X="--first-play parent --searches 800"; out=runs/parentq800/seed_0 ;;
esac
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "control $i seed $s $X start $(date -Is)"
./venv/bin/python src/train.py $A --seed $s $X --out $out
echo "end $(date -Is)"
