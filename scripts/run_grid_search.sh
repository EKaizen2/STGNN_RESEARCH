#!/usr/bin/env bash
# Grid search for the DNN panel and the STGNN full spatial mode.
#
# DNN  (lstm, tcn): one model each for EXXJ.J, ABGJ.J, and NEDJ.J only.
# STGNN (gwn, astgcn, stgat, dygraphformer): one model on all 38 tickers,
#       --spatial-mode full.
#
# Each job searches up to GRID_MAX configurations (default 40) on the three
# feature layouts, then writes the best config and stops. It does not refit
# or score the holdout. Unset TREND_SMOKE_EPOCHS so DNN uses 300 epochs and
# STGNN uses 50, which is what the grid spaces do when that variable is empty.
#
# Saved configs:
#   hyperparameters/grid/dnn/signed/{lstm|tcn}/{feature}/{ticker}.json
#   hyperparameters/grid/stgnn/signed/{algorithm}/{feature}/grid.json
#
# Usage, from the repository root or from anywhere:
#   bash scripts/run_grid_search.sh
#   GRID_MAX=40 bash scripts/run_grid_search.sh

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-/home/ephraimkaizen/anaconda3/envs/lab_env/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  echo "Python not found at $PYTHON. Set PYTHON to the lab_env interpreter." >&2
  exit 1
fi

export CONDA_PREFIX="${CONDA_PREFIX:-/home/ephraimkaizen/anaconda3/envs/lab_env}"
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
unset TREND_SMOKE_EPOCHS

GRID_MAX="${GRID_MAX:-40}"
SEED="${SEED:-42}"
FEATURES=(pointdata trend pointrend)
DNN_ALGORITHMS=(lstm tcn)
DNN_NODES="EXXJ.J,ABGJ.J,NEDJ.J"
STGNN_ALGORITHMS=(gwn astgcn stgat dygraphformer)

LOG_DIR="${ROOT}/logs/grid_search"
mkdir -p "$LOG_DIR"
QUEUE_LOG="${LOG_DIR}/queue.log"

COMMON=(
  --dataset jse_data
  --segmentation-method bottomup
  --eng
  --slope-mode signed
  --window 21
  --horizon 1
  --nruns 1
  --seed "$SEED"
  --deterministic
  --save
  --grid
  --grid-max "$GRID_MAX"
)

failures=()

run_job() {
  local name="$1"
  shift
  local log="${LOG_DIR}/${name}.log"
  echo "" | tee -a "$QUEUE_LOG"
  echo "======== ${name} $(date -Is) ========" | tee -a "$QUEUE_LOG"
  echo "START ${name} $(date -Is)" | tee -a "$QUEUE_LOG"
  echo "Live output follows. A copy is written to ${log}" | tee -a "$QUEUE_LOG"
  if "$@" 2>&1 | tee "$log"; then
    echo "END ${name} exit=0 $(date -Is)" | tee -a "$QUEUE_LOG"
  else
    local code=$?
    echo "END ${name} exit=${code} $(date -Is)" | tee -a "$QUEUE_LOG"
    failures+=("${name} (exit ${code}, log ${log})")
  fi
}

echo "Grid search queue: DNN ${DNN_ALGORITHMS[*]} on ${DNN_NODES}; STGNN full ${STGNN_ALGORITHMS[*]}; features ${FEATURES[*]}; grid-max ${GRID_MAX}" | tee -a "$QUEUE_LOG"

for algorithm in "${DNN_ALGORITHMS[@]}"; do
  for feature in "${FEATURES[@]}"; do
    run_job "dnn_${algorithm}_${feature}" \
      "$PYTHON" -u dnn_main.py \
      --algorithm "$algorithm" \
      --feature "$feature" \
      --nodes "$DNN_NODES" \
      "${COMMON[@]}"
  done
done

for algorithm in "${STGNN_ALGORITHMS[@]}"; do
  for feature in "${FEATURES[@]}"; do
    run_job "stgnn_${algorithm}_${feature}_full" \
      "$PYTHON" -u stgnn/run/stgnn_main.py \
      --algorithm "$algorithm" \
      --feature "$feature" \
      --spatial-mode full \
      "${COMMON[@]}"
  done
done

echo "QUEUE DONE $(date -Is)" | tee -a "$QUEUE_LOG"
if ((${#failures[@]} > 0)); then
  echo "Failed jobs:" | tee -a "$QUEUE_LOG"
  printf '  %s\n' "${failures[@]}" | tee -a "$QUEUE_LOG"
  exit 1
fi
echo "All grid-search jobs finished." | tee -a "$QUEUE_LOG"
