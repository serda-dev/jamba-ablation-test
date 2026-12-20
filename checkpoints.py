"""Local paths of the evaluated checkpoints (read-only; never written to).

cpt: serda-dev/Jamba2-3B-Turkish @ 9524af9e (CPT-only snapshot, the SFT base
     per jamba-sft configs/sft_train.yaml and docs/model_lineage.json).
sft: linguai/Jamba2-3B-Turkish-SFT-v1 (BF16 LoRA step 4500 merged into 9524af9e).
Override with JAMBA_CPT_PATH / JAMBA_SFT_PATH.
"""

import os

CHECKPOINTS = {
    "cpt": os.environ.get(
        "JAMBA_CPT_PATH",
        "/run/media/serda/home_extra/hf-cache/hub/models--serda-dev--Jamba2-3B-Turkish/"
        "snapshots/9524af9e857e0359b8a3dad72bc216b65d3c0acd",
    ),
    "sft": os.environ.get("JAMBA_SFT_PATH", "/run/media/serda/home_extra/models/Jamba2-3B-Turkish-SFT-v1"),
}
