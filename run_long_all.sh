#!/usr/bin/env bash
# Long-context attention ablation: verify streaming, VRAM/speed profile, then
# baseline / L7 / L21 / L7+L21 at 16k-128k for each checkpoint, then the report.
# Needs data/long/ from prepare_long_data.py. Wrapped in systemd-inhibit like run_all.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
PY=${PY:-python}
CKPTS=${CKPTS:-"cpt sft"}

if [[ -z "${ABLATION_INHIBITED:-}" ]] && command -v systemd-inhibit >/dev/null; then
  ABLATION_INHIBITED=1 exec systemd-inhibit --what=sleep:idle --who=jamba-ablation \
    --why="long-context ablation running" "$0" "$@"
fi

$PY ablation/run_long_context.py --checkpoint cpt --verify
$PY ablation/run_long_context.py --checkpoint cpt --profile
for c in $CKPTS; do
  if [[ -f "ablation/results/longctx_${c}_ckpt/results.json" ]] && \
     [[ $(grep -c '"experiment_id"' "ablation/results/longctx_${c}_ckpt/results.json") -ge 16 ]]; then
    echo "skip $c: already complete"; continue
  fi
  $PY ablation/run_long_context.py --checkpoint "$c"
done
$PY ablation/report_long.py
