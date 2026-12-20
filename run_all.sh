#!/usr/bin/env bash
# Full ablation sweep: both checkpoints on both frozen validation sets, then the report.
# Each run: baseline + 2 attention + 26 mamba + 28 MLP + 28 layer = 85 evaluations.
# A run whose run_config.json already records the final baseline re-run is skipped.
# Wrapped in systemd-inhibit: a suspend mid-run leaves the CUDA context hung.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
PY=${PY:-python}
CPT_CHUNKS=${CPT_CHUNKS:-128}   # 128 x 1024 tokens

if [[ -z "${ABLATION_INHIBITED:-}" ]] && command -v systemd-inhibit >/dev/null; then
  ABLATION_INHIBITED=1 exec systemd-inhibit --what=sleep:idle --who=jamba-ablation \
    --why="ablation sweep running" "$0" "$@"
fi

run() {  # run <checkpoint> <dataset> [extra args]
  local cfg="ablation/results/$1_ckpt__$2_val/run_config.json"
  if [[ -f "$cfg" ]] && grep -q baseline_rerun_loss "$cfg"; then
    echo "skip $1/$2: already complete"; return
  fi
  $PY ablation/run_ablation.py --checkpoint "$1" --dataset "$2" "${@:3}"
}

run cpt cpt --limit "$CPT_CHUNKS"
run sft sft
run sft cpt --limit "$CPT_CHUNKS"
run cpt sft
$PY ablation/report.py
