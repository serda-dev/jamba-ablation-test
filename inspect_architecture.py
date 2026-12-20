#!/usr/bin/env python3
"""Print the real layer organisation of a Jamba checkpoint.

Builds the transformers JambaForCausalLM class from the checkpoint's own
config.json on the meta device (no weights, no VRAM) and lists, per decoder
layer, every direct sub-module with its type and parameter count.

    python ablation/inspect_architecture.py --checkpoint cpt [--csv out.csv]
"""

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
from transformers import AutoConfig, AutoModelForCausalLM  # noqa: E402

from checkpoints import CHECKPOINTS  # noqa: E402


def n_params(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", choices=sorted(CHECKPOINTS), default="cpt")
    parser.add_argument("--csv", type=str, default=None)
    args = parser.parse_args()

    config = AutoConfig.from_pretrained(CHECKPOINTS[args.checkpoint])
    config._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config)

    rows = []
    for name, module in model.named_modules():
        parts = name.split(".")
        # model.layers.<i>.<child>  -> one row per direct child of a decoder layer
        if len(parts) == 4 and parts[:2] == ["model", "layers"]:
            rows.append({"layer": int(parts[2]), "module": name, "type": type(module).__name__,
                         "params": n_params(module)})
        elif name in {"model.embed_tokens", "model.final_layernorm", "lm_head"}:
            rows.append({"layer": "", "module": name, "type": type(module).__name__, "params": n_params(module)})

    print(f"{'layer':>5}  {'module':<34} {'type':<22} {'params':>13}")
    for r in rows:
        print(f"{str(r['layer']):>5}  {r['module']:<34} {r['type']:<22} {r['params']:>13,}")

    layer_types = [type(layer).__name__ for layer in model.model.layers]
    mixers = Counter(config.layers_block_type)
    print()
    print(f"model class            : {type(model).__name__} (checkpoint saved with transformers {config.transformers_version})")
    print(f"decoder layers         : {config.num_hidden_layers}")
    print(f"layers_block_type      : {dict(mixers)}")
    print(f"attention layer indices: {[i for i, t in enumerate(config.layers_block_type) if t == 'attention']}")
    print(f"mamba layer indices    : {[i for i, t in enumerate(config.layers_block_type) if t == 'mamba']}")
    print(f"experts per layer      : {sorted(set(config.layers_num_experts))} "
          f"({'dense JambaMLP everywhere' if max(config.layers_num_experts) == 1 else 'MoE layers present'})")
    print(f"decoder layer classes  : {dict(Counter(layer_types))}")
    print(f"tie_word_embeddings    : {config.tie_word_embeddings}")
    total = n_params(model)
    print(f"total params (unique)  : {total:,}")

    if args.csv:
        Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["layer", "module", "type", "params"])
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {args.csv}")


if __name__ == "__main__":
    main()
