#!/bin/bash
# Run from any working directory. SSH must already be configured.
set -eu
target=${URBANEV_SSH:-hpcmaster}
dir=${URBANEV_REMOTE:-urbanev-frontier-20261208}
[[ $dir =~ ^[a-zA-Z0-9_.-]+$ && $dir != . && $dir != .. ]] || exit 2
cd "$(dirname "$0")/../.."
case "${1:-}" in
  upload)
    ssh "$target" "mkdir -p $dir/{logs,work,数据,实验}"
    rsync -a 数据/occupancy.csv 数据/inf.csv "$target:$dir/数据/"
    rsync -a --exclude='__pycache__' --exclude='.DS_Store' 实验/{data.py,metrics.py,frontier.py,frontier_models} "$target:$dir/实验/"
    if [[ -f 实验/timer_zeroshot.py ]]; then
      rsync -a 实验/timer_zeroshot.py "$target:$dir/实验/"
    fi
    rsync -a 实验/frontier_cluster/job.sh "$target:$dir/job.sh"
    ;;
  timer-weights)
    [[ -f ${2:?pass the absolute path to the prepared state_dict} ]] || exit 2
    ssh "$target" "mkdir -p $dir/weights"
    rsync -a "$2" "$target:$dir/weights/Timer_forecast_1.0_weights.pt"
    ;;
  timer-download)
    ssh "$target" "test -s $dir/结果/timer_zeroshot/run.json"
    mkdir -p 结果/timer_zeroshot
    rsync -a "$target:$dir/结果/timer_zeroshot/" 结果/timer_zeroshot/
    ;;
  timer-submit)
    ssh "$target" "cd $dir && sbatch --parsable --output=logs/urbanev_timer_%j.log job.sh timer"
    ;;
  submit)
    indices=${2:-0-17}
    [[ $indices =~ ^[0-9,-]+$ ]] || exit 2
    if [[ ${3:-cuda} == cpu ]]; then
      ssh "$target" "cd $dir && sbatch --parsable -p 9654 --gres=none --export=ALL,URBANEV_DEVICE=cpu --array=$indices%4 job.sh"
    else
      ssh "$target" "cd $dir && sbatch --parsable --array=$indices%4 job.sh"
    fi
    ;;
  download)
    mkdir -p 结果/frontier_runs
    # A run is transferable after the driver writes its final manifest.
    list=$(mktemp)
    trap 'rm -f "$list"' EXIT
    ssh "$target" "cd $dir/结果/frontier_runs && find . -mindepth 2 -maxdepth 2 -name run.json -printf '%h/\n'" > "$list"
    rsync -ar --files-from="$list" --exclude='*.tmp' "$target:$dir/结果/frontier_runs/" 结果/frontier_runs/
    ;;
  *)
    echo "Usage: $0 {upload|submit [0-17] [cuda|cpu]|download|timer-weights ABS_PATH|timer-submit|timer-download}" >&2
    exit 2
    ;;
esac
