"""Local paths of the evaluated checkpoints (read-only; never written to).

cpt: serda-dev/Jamba2-3B-Turkish @ 9524af9e (CPT-only snapshot, the SFT base
     per jamba-sft configs/sft_train.yaml and docs/model_lineage.json).
sft: linguai/Jamba2-3B-Turkish-SFT-v1 (BF16 LoRA step 4500 merged into 9524af9e).

Set JAMBA_CPT_PATH / JAMBA_SFT_PATH to the local checkpoint folders. No machine-specific
default is kept in the repository; a missing variable fails with a clear message when used.
"""

import os
from collections.abc import Mapping
from pathlib import Path

ENV = {"cpt": "JAMBA_CPT_PATH", "sft": "JAMBA_SFT_PATH"}


class _Checkpoints(Mapping):
    """name -> local path, read from the environment on access (keys work without it)."""

    def __getitem__(self, name: str) -> str:
        var = ENV[name]
        path = os.environ.get(var)
        if not path:
            raise SystemExit(f"{var} is not set: export it to the local '{name}' checkpoint folder")
        return path

    def __iter__(self):
        return iter(ENV)

    def __len__(self) -> int:
        return len(ENV)


CHECKPOINTS = _Checkpoints()


def public_path(path: str) -> str:
    """Path as written to results/manifests: no user or machine-specific prefix.

    HF cache snapshots keep 'models--<org>--<name>/snapshots/<sha>'; other folders keep their name."""
    parts = Path(path).parts
    for i, p in enumerate(parts):
        if p.startswith("models--"):
            return "/".join(parts[i:])
    return Path(path).name
