#!/usr/bin/env python3
"""Environment and checkpoint smoke test for the ablation environment.

Checks, in order: CUDA visibility, Mamba/causal-conv1d kernels, tokenizer load,
checkpoint load (through the CPT repo's src.model.load), and one forward pass.

    python ablation/smoke_test.py --checkpoint cpt
    python ablation/smoke_test.py --checkpoint sft
    python ablation/smoke_test.py --skip-model
"""

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

from checkpoints import CHECKPOINTS  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", choices=sorted(CHECKPOINTS), default="cpt")
    parser.add_argument("--skip-model", action="store_true")
    args = parser.parse_args()

    print(f"[1] torch {torch.__version__} (CUDA runtime {torch.version.cuda}), cuda available={torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        print("FAIL: CUDA not visible")
        return 1
    print(f"    device: {torch.cuda.get_device_name(0)} sm_{''.join(map(str, torch.cuda.get_device_capability(0)))}")

    import causal_conv1d
    import mamba_ssm
    import triton
    from causal_conv1d import causal_conv1d_fn
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
    from transformers.models.jamba import modeling_jamba

    print(f"[2] mamba_ssm {mamba_ssm.__version__}, causal_conv1d {causal_conv1d.__version__}, triton {triton.__version__}")
    print(f"    HF Jamba fast path available: {modeling_jamba.is_fast_path_available}")
    # Run both CUDA extensions once so a wrong arch/ABI fails here, not mid-eval.
    x = torch.randn(1, 64, 32, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(64, 4, device="cuda", dtype=torch.bfloat16)
    y = causal_conv1d_fn(x, w, None, activation="silu")
    A = -torch.rand(64, 16, device="cuda")
    B = torch.randn(1, 16, 32, device="cuda", dtype=torch.bfloat16)
    C = torch.randn(1, 16, 32, device="cuda", dtype=torch.bfloat16)
    dt = torch.rand(1, 64, 32, device="cuda", dtype=torch.bfloat16)
    z = selective_scan_fn(y, dt, A, B, C, None, None, None, delta_softplus=True)
    torch.cuda.synchronize()
    print(f"    causal_conv1d + selective_scan kernels ran: finite={bool(torch.isfinite(z).all())}")
    if not modeling_jamba.is_fast_path_available:
        print("FAIL: Jamba would fall back to the slow Mamba path")
        return 1
    if args.skip_model:
        return 0

    from src.model.load import load_model, load_tokenizer

    ckpt = CHECKPOINTS[args.checkpoint]
    tokenizer = load_tokenizer(ckpt)
    sample = "Türkiye'nin başkenti Ankara'dır ve şehir İç Anadolu Bölgesi'nde yer alır."
    ids = tokenizer(sample, return_tensors="pt")
    print(f"[3] tokenizer: len={len(tokenizer)} pad={tokenizer.pad_token_id} eos={tokenizer.eos_token_id} "
          f"bos={tokenizer.bos_token_id} sample_tokens={ids['input_ids'].shape[1]}")

    t0 = time.time()
    model = load_model(ckpt, tokenizer=tokenizer, torch_dtype="bfloat16", attn_implementation="sdpa",
                       use_mamba_kernels=True, use_cache=False, device="cuda")
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[4] model {type(model).__name__} loaded in {time.time() - t0:.1f}s, params={n_params:,}, "
          f"dtype={next(model.parameters()).dtype}, vram={torch.cuda.memory_allocated() / 2**30:.2f} GiB")

    ids = {k: v.cuda() for k, v in ids.items()}
    with torch.inference_mode():
        out = model(**ids, labels=ids["input_ids"], use_cache=False)
    print(f"[5] forward ok: logits={tuple(out.logits.shape)} loss={out.loss.item():.4f} "
          f"finite={bool(torch.isfinite(out.logits).all())} peak_vram={torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
