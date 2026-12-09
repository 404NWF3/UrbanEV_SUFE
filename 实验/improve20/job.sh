#!/bin/bash
#SBATCH -p 4090
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --no-requeue
#SBATCH -J urban20
#SBATCH -o logs/%A_%a.log
set -eu
envdir=/data/anaconda3/envs/pytorch
export LD_LIBRARY_PATH="$envdir/lib:/data/anaconda3/lib:${LD_LIBRARY_PATH:-}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export URBANEV_WORK="$PWD/work"
seeds=(17 29 43)
n=${SLURM_ARRAY_TASK_ID:?array required}
i=$(( n / 3 ))
seed=${seeds[$(( n % 3 ))]}
exec "$envdir/bin/python" -u 实验/improve20/driver.py "$1" "$i" "$seed"
