#!/usr/bin/env python3
"""Inference-only component ablation for Jamba2-3B-Turkish checkpoints.

Every Jamba decoder layer is pre-norm:
    h   = x + mixer(input_layernorm(x))        mixer = self_attn | mamba
    out = h + feed_forward(pre_ff_layernorm(h))
Ablating a component replaces its output (the residual *branch*) with zeros
through a forward hook, so the residual stream and every RMSNorm keep running
unchanged. A whole-layer ablation returns the layer's input hidden state as its
output (identity bypass). Weights are never modified or saved.

Data pipelines are the training ones:
  cpt  ablation/data/cpt_val.jsonl -> src.data.tokenize_pack.pack_and_tokenize
       (no special tokens, EOS between docs, fixed seq_len chunks), labels = input_ids.
  sft  ablation/data/sft_val.jsonl -> jamba-sft format_converter.convert_to_messages
       + chat_template.apply_sft_template (prompt tokens -100, pad -100),
       attention_mask = input_ids != pad (StreamingSFTDataset).
Loss = sum of token cross-entropy over labels != -100 / number of such tokens.

    python ablation/run_ablation.py --checkpoint cpt --dataset cpt
    python ablation/run_ablation.py --checkpoint sft --dataset sft --verify --limit 16
"""

import argparse
import csv
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
# jamba-sft checkout, by default a sibling of the mamba-turkish-cptraining checkout (see README)
SFT_REPO = Path(os.environ.get("JAMBA_SFT_REPO", HERE.parent.parent / "jamba-sft"))
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(HERE))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from checkpoints import CHECKPOINTS, public_path  # noqa: E402
from src.data.tokenize_pack import pack_and_tokenize  # noqa: E402
from src.model.load import load_model, load_tokenizer  # noqa: E402

FIELDS = ["experiment_id", "checkpoint", "dataset", "disabled_component", "layer_index", "module",
          "baseline_loss", "ablation_loss", "delta_loss", "perplexity", "baseline_perplexity",
          "evaluated_tokens", "eval_duration_s", "peak_vram_gib"]


def load_sft_module(name: str):
    """jamba-sft is a separate `src` package; load its data helpers by file path."""
    spec = importlib.util.spec_from_file_location(f"jamba_sft_{name}", SFT_REPO / "src" / "data" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ----------------------------------------------------------------------------- data

def build_batches(dataset: str, tokenizer, seq_len: int, limit: int, batch_tokens: int) -> list[dict]:
    rows = [json.loads(line) for line in (HERE / "data" / f"{dataset}_val.jsonl").open(encoding="utf-8")]
    if dataset == "cpt":
        chunks = pack_and_tokenize((r["text"] for r in rows), tokenizer, seq_len=seq_len,
                                   show_progress=False, max_chunks=limit)[:limit]
        if len(chunks) < limit:
            raise ValueError(f"cpt_val.jsonl yields only {len(chunks)} chunks of {seq_len}")
        samples = []
        for ids in chunks:
            ids_t = torch.tensor(ids)
            labels = ids_t.clone()
            labels[ids_t == tokenizer.pad_token_id] = -100
            samples.append({"input_ids": ids_t, "labels": labels, "attention_mask": None})
    else:
        convert = load_sft_module("format_converter").convert_to_messages
        apply_template = load_sft_module("chat_template").apply_sft_template
        samples = []
        for row in rows[:limit]:
            out = apply_template(convert(row), tokenizer, max_seq_len=seq_len)
            if out is None:
                continue
            ids_t, labels = torch.tensor(out[0]), torch.tensor(out[1])
            samples.append({"input_ids": ids_t, "labels": labels,
                            "attention_mask": (ids_t != tokenizer.pad_token_id).long()})
        # Right padding + causal model: trailing pad columns cannot influence
        # earlier positions, so trim each batch to its longest real sequence and
        # group similar lengths. The order is fixed, so every experiment sees the
        # identical batches.
        samples.sort(key=lambda s: int(s["attention_mask"].sum()))

    # Greedy fixed grouping under a token budget (rows * padded width), which
    # bounds the logits memory on an 8 GB GPU. Deterministic for a given input.
    def width(s):
        return seq_len if s["attention_mask"] is None else int(s["attention_mask"].sum())

    groups, current = [], []
    for s in samples:
        if current and (len(current) + 1) * width(s) > batch_tokens:
            groups.append(current)
            current = []
        current.append(s)
    groups.append(current)

    batches = []
    for group in groups:
        batch = {"input_ids": torch.stack([s["input_ids"] for s in group]),
                 "labels": torch.stack([s["labels"] for s in group])}
        if group[0]["attention_mask"] is not None:
            mask = torch.stack([s["attention_mask"] for s in group])
            width = int(mask.sum(dim=1).max())
            batch = {k: v[:, :width] for k, v in batch.items()}
            batch["attention_mask"] = mask[:, :width]
        batches.append(batch)
    return batches


# ----------------------------------------------------------------------------- eval

@torch.inference_mode()
def evaluate(model, batches: list[dict]) -> dict:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    loss_sum = torch.zeros((), dtype=torch.float64, device="cuda")
    n_tokens = 0
    for batch in batches:
        batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
        logits = model(input_ids=batch["input_ids"], attention_mask=batch.get("attention_mask"),
                       use_cache=False).logits
        shift_labels = batch["labels"][:, 1:]
        for row in range(logits.size(0)):  # fp32 CE one row at a time to bound memory
            loss_sum += F.cross_entropy(logits[row, :-1].float(), shift_labels[row],
                                        ignore_index=-100, reduction="sum").double()
        n_tokens += int((shift_labels != -100).sum())
        del logits
    torch.cuda.synchronize()
    loss = (loss_sum / n_tokens).item()
    return {"loss": loss, "tokens": n_tokens, "duration": time.time() - start,
            "peak_vram": torch.cuda.max_memory_allocated() / 2**30}


# ----------------------------------------------------------------------------- hooks

def zero_branch(module, args, output):
    """Zero a residual-branch output; keep any extra tuple items (attn weights, cache)."""
    if isinstance(output, tuple):
        return (torch.zeros_like(output[0]),) + output[1:]
    return torch.zeros_like(output)


def bypass_layer(module, args, kwargs, output):
    """Decoder layer returns (hidden_states, ...); pass its input through instead."""
    hidden_in = args[0] if args else kwargs["hidden_states"]
    return (hidden_in,) + tuple(output[1:])


def identity_hook(module, args, output):
    return output


def experiments(model) -> list[dict]:
    exps = [{"id": "baseline", "component": "none", "layer": None, "module": ""}]
    layers = model.model.layers
    for kind, attr in (("attention", "self_attn"), ("mamba", "mamba")):
        for i, layer in enumerate(layers):
            if hasattr(layer, attr):
                exps.append({"id": f"{kind}_L{i:02d}", "component": kind, "layer": i,
                             "module": f"model.layers.{i}.{attr}"})
    for i in range(len(layers)):
        exps.append({"id": f"mlp_L{i:02d}", "component": "mlp", "layer": i,
                     "module": f"model.layers.{i}.feed_forward"})
    for i in range(len(layers)):
        exps.append({"id": f"layer_L{i:02d}", "component": "layer", "layer": i, "module": f"model.layers.{i}"})
    return exps


def attach(model, exp: dict) -> list:
    if exp["component"] == "none":
        return []
    module = model.get_submodule(exp["module"])
    if exp["component"] == "layer":
        return [module.register_forward_hook(bypass_layer, with_kwargs=True)]
    return [module.register_forward_hook(zero_branch)]


def assert_no_hooks(model) -> None:
    leftover = [n for n, m in model.named_modules() if m._forward_hooks or m._forward_pre_hooks]
    if leftover:
        raise RuntimeError(f"hooks still attached: {leftover[:5]}")


def run_with(model, batches, handles_fn) -> dict:
    handles = handles_fn()
    try:
        return evaluate(model, batches)
    finally:
        for h in handles:
            h.remove()
        assert_no_hooks(model)


# ----------------------------------------------------------------------------- verification

def verify(model, batches, checkpoint: str, dataset: str) -> None:
    """Sanity checks that the hooks act exactly where intended."""
    base = run_with(model, batches, lambda: [])
    print(f"[verify] baseline loss={base['loss']:.6f} tokens={base['tokens']}")

    # 1. Our token-weighted loss equals HF's built-in causal LM loss on a single batch.
    b = {k: v[:1].cuda() for k, v in batches[-1].items()}
    with torch.inference_mode():
        hf = model(input_ids=b["input_ids"], attention_mask=b.get("attention_mask"), labels=b["labels"],
                   use_cache=False).loss.item()
    ours = run_with(model, [{k: v[:1] for k, v in batches[-1].items()}], lambda: [])["loss"]
    print(f"[verify] 1 row HF loss={hf:.6f} ours={ours:.6f} |diff|={abs(hf - ours):.2e}")
    assert abs(hf - ours) < 1e-3

    # 2. Pass-through hooks on every target leave the loss bit-identical.
    targets = [e["module"] for e in experiments(model) if e["component"] != "none"]
    ident = run_with(model, batches, lambda: [model.get_submodule(m).register_forward_hook(identity_hook)
                                              for m in targets])
    print(f"[verify] identity hooks on {len(targets)} modules: loss={ident['loss']:.6f} "
          f"diff={ident['loss'] - base['loss']:.2e}")
    assert ident["loss"] == base["loss"]

    # 3. Zeroing a layer's mixer *and* MLP branch == bypassing the whole layer
    #    (out = x + 0 + 0), for one attention and one mamba layer.
    layers = model.model.layers
    for i in (next(i for i, l in enumerate(layers) if hasattr(l, "self_attn")), 0):
        mixer = "self_attn" if hasattr(layers[i], "self_attn") else "mamba"
        both = run_with(model, batches, lambda: [getattr(layers[i], mixer).register_forward_hook(zero_branch),
                                                 layers[i].feed_forward.register_forward_hook(zero_branch)])
        bypass = run_with(model, batches, lambda: attach(model, {"component": "layer", "module": f"model.layers.{i}"}))
        print(f"[verify] layer {i} ({mixer}): zero mixer+mlp={both['loss']:.6f} bypass={bypass['loss']:.6f}")
        assert abs(both["loss"] - bypass["loss"]) < 1e-4

    # 4. A zeroed branch really is zero at the residual add: capture the layer
    #    input/output with the mixer ablated; out - x must equal the MLP branch.
    captured = {}
    i = 0
    h1 = layers[i].mamba.register_forward_hook(zero_branch)
    h2 = layers[i].register_forward_hook(lambda m, a, k, o: captured.update(x=k.get("hidden_states", a[0] if a else None), out=o[0]), with_kwargs=True)
    h3 = layers[i].feed_forward.register_forward_hook(lambda m, a, o: captured.update(ff=o))
    try:
        with torch.inference_mode():
            model(input_ids=b["input_ids"][:1, :64], use_cache=False)
    finally:
        for h in (h1, h2, h3):
            h.remove()
    assert_no_hooks(model)
    x = captured["x"] if captured["x"] is not None else None
    err = (captured["out"] - x - captured["ff"]).abs().max().item()
    print(f"[verify] layer 0 mamba zeroed: max|out - x - ffn(norm(x))| = {err:.2e}")
    assert err < 1e-2

    # 5. Hooks removed -> baseline reproduces exactly.
    again = run_with(model, batches, lambda: [])
    print(f"[verify] baseline after hooks removed: {again['loss']:.6f} (identical={again['loss'] == base['loss']})")
    assert again["loss"] == base["loss"]
    print(f"[verify] {checkpoint}/{dataset}: all checks passed")


# ----------------------------------------------------------------------------- main

def save(results: list[dict], out_dir: Path) -> None:
    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    with open(out_dir / "results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(results)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", choices=sorted(CHECKPOINTS), required=True)
    parser.add_argument("--dataset", choices=["cpt", "sft"], required=True)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--limit", type=int, default=None,
                        help="cpt: number of packed chunks (default 64); sft: number of rows (default all)")
    parser.add_argument("--batch-tokens", type=int, default=2048,
                        help="max rows*padded_width per batch (cpt: 2048 -> 2 x 1024 chunks)")
    parser.add_argument("--only", nargs="*", default=None,
                        help="component kinds to run: attention mamba mlp layer (baseline always runs)")
    parser.add_argument("--verify", action="store_true", help="run hook sanity checks and exit")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    limit = args.limit or (64 if args.dataset == "cpt" else 10**9)
    torch.manual_seed(0)

    ckpt_path = CHECKPOINTS[args.checkpoint]
    tokenizer = load_tokenizer(ckpt_path)
    model = load_model(ckpt_path, tokenizer=tokenizer, torch_dtype="bfloat16", attn_implementation="sdpa",
                       use_mamba_kernels=True, use_cache=False, device="cuda")
    model.eval()
    model.requires_grad_(False)

    batches = build_batches(args.dataset, tokenizer, args.seq_len, limit, args.batch_tokens)
    print(f"{args.checkpoint}/{args.dataset}: {sum(len(b['input_ids']) for b in batches)} sequences in "
          f"{len(batches)} batches, seq_len={args.seq_len}, batch_tokens={args.batch_tokens}")

    if args.verify:
        verify(model, batches, args.checkpoint, args.dataset)
        return 0

    out_dir = Path(args.out_dir or HERE / "results" / f"{args.checkpoint}_ckpt__{args.dataset}_val")
    out_dir.mkdir(parents=True, exist_ok=True)
    exps = [e for e in experiments(model) if e["component"] == "none" or not args.only or e["component"] in args.only]
    (out_dir / "run_config.json").write_text(json.dumps({
        "checkpoint": args.checkpoint, "checkpoint_path": public_path(ckpt_path), "dataset": args.dataset,
        "data_manifest": json.loads((HERE / "data" / "manifest.json").read_text())[f"{args.dataset}_val"]["sha256"],
        "seq_len": args.seq_len, "limit": limit, "batch_tokens": args.batch_tokens, "num_batches": len(batches),
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "experiments": len(exps)}, indent=2) + "\n")

    results, base = [], None
    for n, exp in enumerate(exps, 1):
        r = run_with(model, batches, lambda: attach(model, exp))
        if base is None:
            base = r
        results.append({
            "experiment_id": exp["id"], "checkpoint": args.checkpoint.upper(), "dataset": args.dataset,
            "disabled_component": exp["component"], "layer_index": exp["layer"], "module": exp["module"],
            "baseline_loss": round(base["loss"], 6), "ablation_loss": round(r["loss"], 6),
            "delta_loss": round(r["loss"] - base["loss"], 6),
            "perplexity": round(math.exp(min(r["loss"], 50)), 4),
            "baseline_perplexity": round(math.exp(base["loss"]), 4),
            "evaluated_tokens": r["tokens"], "eval_duration_s": round(r["duration"], 2),
            "peak_vram_gib": round(r["peak_vram"], 3)})
        save(results, out_dir)
        print(f"[{n:3d}/{len(exps)}] {exp['id']:<14} loss={r['loss']:.4f} delta={r['loss'] - base['loss']:+.4f} "
              f"tokens={r['tokens']} {r['duration']:.1f}s vram={r['peak_vram']:.2f}GiB", flush=True)

    # Clean-model check: baseline again after all hooks were attached and removed.
    final = run_with(model, batches, lambda: [])
    drift = final["loss"] - base["loss"]
    print(f"baseline re-run after all experiments: {final['loss']:.6f} (drift {drift:+.2e})")
    (out_dir / "run_config.json").write_text(json.dumps({
        **json.loads((out_dir / "run_config.json").read_text()), "baseline_rerun_loss": final["loss"],
        "baseline_rerun_drift": drift}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
