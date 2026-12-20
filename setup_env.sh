#!/usr/bin/env bash
# Create the inference-only ablation environment from ablation/environment.yml.
#
# The CONDA_* overrides keep conda on conda-forge only. Without them conda
# consults the Anaconda `defaults` channels from ~/.condarc, which require an
# interactive Terms-of-Service acceptance before any solve.
set -euo pipefail
cd "$(dirname "$0")/.."

CONDA_CHANNELS=conda-forge \
CONDA_DEFAULT_CHANNELS=https://conda.anaconda.org/conda-forge \
  conda env create -f ablation/environment.yml

conda run -n jamba_ablation python ablation/smoke_test.py --skip-model
