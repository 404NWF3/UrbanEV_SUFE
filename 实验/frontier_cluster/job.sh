#!/bin/bash
#SBATCH --partition=4090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --job-name=urbanev
#SBATCH --output=logs/%x_%A_%a.log
set -eu
export URBANEV_WORK="$PWD/work"
export URBANEV_TORCH_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
envdir=/data/anaconda3/envs/pytorch
export LD_LIBRARY_PATH="$envdir/lib:/data/anaconda3/lib:${LD_LIBRARY_PATH:-}"
if [[ ${1:-} == timer ]]; then
    exec "$envdir/bin/python" -u 实验/timer_zeroshot.py score --weights weights/Timer_forecast_1.0_weights.pt --device cuda --batch-size 512
fi
models=(PatchTST iTransformer-275 iTransformer-1 DLinear TimeMixer Informer)
seeds=(17 29 43)
index=${SLURM_ARRAY_TASK_ID:?submit as array 0-17}
model=${models[$((index/3))]}
seed=${seeds[$((index%3))]}
exec "$envdir/bin/python" -u 实验/frontier.py --model "$model" --seed "$seed" --device "${URBANEV_DEVICE:-cuda}"
