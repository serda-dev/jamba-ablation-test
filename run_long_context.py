"""Long-context attention ablation for Jamba2-3B-Turkish (inference only, 16k-128k tokens).

Mamba layers are never removed. Only the two attention layers (L7, L21) are disabled, one at a
time and then together, with the same forward hooks as run_ablation.py (zero_branch).

Why streaming: one full forward over 128k tokens does not fit in 8 GB (the logits alone are
128k x 69632 x 2 B = 17 GB, Mamba in_proj activations about 2.7 GB per layer). HF's Jamba cannot
stream either: its Mamba mixer ignores the cached state whenever seq_len > 1. So for this script
two forwards are replaced at runtime (the weights and the CUDA kernels stay the same):

  * JambaMambaMixer: the conv state (last d_conv-1 inputs) and the SSM state are carried from
    chunk to chunk. mamba_ssm's selective_scan_fn has no initial-state argument, so the carried
    state h0 is written into the scan by d_state prefix steps (B = one-hot, tiny delta, u scaled
    so the state after them is exactly h0) whose outputs are dropped. Same kernel, fp32 inputs.
  * JambaSdpaAttention: keys/values of earlier chunks are kept (1 KV head: ~0.5 MiB per 1k
    tokens per layer). Each chunk attends to them without a mask plus to itself causally; the
    two partial results are merged with their log-sum-exp (mask-free, ~80 MiB extra at 128k).

`--verify` checks the streamed loss against HF's own unpatched full-sequence forward at a length
that still fits. The logits are never formed for the whole chunk: lm_head runs on 1k rows at a time.

    python ablation/run_long_context.py --checkpoint cpt --verify
    python ablation/run_long_context.py --checkpoint cpt --profile
    python ablation/run_long_context.py --checkpoint cpt --lengths 16384 32768 65536 131072
"""

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from transformers.models.jamba import modeling_jamba as mj  # noqa: E402

from checkpoints import CHECKPOINTS, public_path  # noqa: E402
from run_ablation import assert_no_hooks, zero_branch  # noqa: E402
from src.model.load import load_model, load_tokenizer  # noqa: E402

ATTN_LAYERS = [7, 21]
BUCKETS = [0, 1024, 4096, 16384, 32768, 65536, 131072]
FIELDS = ["experiment_id", "checkpoint", "context_len", "disabled", "baseline_loss", "loss", "delta_loss",
          "perplexity", "evaluated_tokens", "windows", "eval_duration_s", "tokens_per_s", "peak_vram_gib", "chunk",
          "start_layer"]
EFFICIENT_ATTN = torch.ops.aten._scaled_dot_product_efficient_attention

# ----------------------------------------------------------------------------- streaming forwards


def mamba_stream_forward(self, hidden_states, cache_params=None, attention_mask=None):
    """JambaMambaMixer.cuda_kernels_forward with conv/SSM state carried in self._stream."""
    state = getattr(self, "_stream", None)
    seq_len = hidden_states.shape[1]
    x, gate = self.in_proj(hidden_states).transpose(1, 2).chunk(2, dim=1)

    k = self.conv_kernel_size
    conv_w = self.conv1d.weight.view(self.conv1d.weight.size(0), self.conv1d.weight.size(2))
    x_in = x if state is None else torch.cat([state["conv"], x], dim=-1)
    x = mj.causal_conv1d_fn(x_in, conv_w, self.conv1d.bias, activation=self.activation)[..., -seq_len:]
    conv_tail = x_in[..., -(k - 1):].clone()

    time_step, B, C = torch.split(self.x_proj(x.transpose(1, 2)),
                                  [self.time_step_rank, self.ssm_state_size, self.ssm_state_size], dim=-1)
    time_step, B, C = self.dt_layernorm(time_step), self.b_layernorm(B), self.c_layernorm(C)
    dt = F.linear(time_step, self.dt_proj.weight).transpose(1, 2)  # bias goes to the kernel, as in HF
    dt_bias = self.dt_proj.bias.float()
    A = -torch.exp(self.A_log.float())
    B, C = B.transpose(1, 2).contiguous(), C.transpose(1, 2).contiguous()
    x = x.contiguous()  # the sliced conv output starts at an odd offset: misaligned for the scan kernel

    if state is None:
        y, h_last = mj.selective_scan_fn(x, dt, A, B, C, self.D.float(), gate, dt_bias,
                                         delta_softplus=True, return_last_state=True)
    else:
        # selective_scan_fn has no initial state, so n prefix steps write it into the scan:
        # step k has B = e_k, delta = eps, u[d] = h0[d,k] / (eps * exp(eps*A[d,k]*(n-1-k))), which
        # leaves exactly h0 after n steps (later prefix steps only decay component k by exp(eps*A)).
        # Their outputs are dropped (C = 0). fp32 so that u = h0/eps loses no precision.
        h0 = state["ssm"]                                                     # (b, d, n) fp32
        n, bsz = self.ssm_state_size, x.shape[0]
        eps_pre = math.log(math.expm1(1e-3))
        eps = F.softplus(torch.full_like(dt_bias, eps_pre))                   # delta of the prefix steps
        steps_left = torch.arange(n - 1, -1, -1, device=x.device, dtype=torch.float32)
        u_pre = h0 / (eps[None, :, None] * torch.exp(eps[None, :, None] * A[None] * steps_left))
        dt_pre = (eps_pre - dt_bias)[None, :, None].expand(bsz, -1, n)
        eye = torch.eye(n, device=x.device)[None].expand(bsz, -1, -1)
        y, h_last = mj.selective_scan_fn(
            torch.cat([u_pre, x.float()], -1).contiguous(),
            torch.cat([dt_pre, dt.float()], -1).contiguous(),
            A,
            torch.cat([eye, B.float()], -1).contiguous(),
            torch.cat([torch.zeros_like(eye), C.float()], -1).contiguous(),
            self.D.float(),
            torch.cat([torch.zeros_like(u_pre), gate.float()], -1).contiguous(),
            dt_bias, delta_softplus=True, return_last_state=True)
        y = y[..., n:].to(hidden_states.dtype)
    self._stream = {"conv": conv_tail, "ssm": h_last.float()}
    return self.out_proj(y.transpose(1, 2))


def attention_stream_forward(self, hidden_states, attention_mask=None, position_ids=None, past_key_values=None,
                             output_attentions=False, use_cache=False, cache_position=None, **kwargs):
    """JambaSdpaAttention forward with keys/values of earlier chunks kept in self._stream."""
    bsz, q_len, _ = hidden_states.shape
    q = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
    k = self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    v = self.v_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    state = getattr(self, "_stream", None)
    past = 0 if state is None else state["k"].shape[2]
    k_all = k if state is None else torch.cat([state["k"], k], dim=2)
    v_all = v if state is None else torch.cat([state["v"], v], dim=2)
    self._stream = {"k": k_all, "v": v_all}

    def rep(t):  # 1 KV head -> num_heads as a stride-0 view, no copy
        return t.expand(-1, self.num_heads, -1, -1)

    out, lse = EFFICIENT_ATTN(q, rep(k), rep(v), None, past > 0, 0.0, True)[:2]
    if past:
        out_p, lse_p = EFFICIENT_ATTN(q, rep(k_all[:, :, :past]), rep(v_all[:, :, :past]), None, True)[:2]
        lse, lse_p = lse[..., :q_len, None], lse_p[..., :q_len, None]
        m = torch.maximum(lse, lse_p)
        w, w_p = torch.exp(lse - m), torch.exp(lse_p - m)
        out = ((out.float() * w + out_p.float() * w_p) / (w + w_p)).to(q.dtype)
    out = out.transpose(1, 2).reshape(bsz, q_len, self.hidden_size)
    return self.o_proj(out), None, None


def set_streaming(on: bool) -> None:
    mj.JambaMambaMixer.forward = mamba_stream_forward if on else ORIGINAL["mamba"]
    mj.JambaSdpaAttention.forward = attention_stream_forward if on else ORIGINAL["attn"]


ORIGINAL = {"mamba": mj.JambaMambaMixer.forward, "attn": mj.JambaSdpaAttention.forward}


def reset_state(model) -> None:
    for m in model.modules():
        if hasattr(m, "_stream"):
            del m._stream


# ----------------------------------------------------------------------------- loss


def token_losses(model, hidden, targets) -> torch.Tensor:
    """fp32 CE per position, lm_head on 1024 rows at a time (no full logits tensor)."""
    out = torch.empty(targets.numel(), device=hidden.device, dtype=torch.float32)
    for s in range(0, targets.numel(), 1024):
        logits = model.lm_head(hidden[s:s + 1024]).float()
        out[s:s + 1024] = F.cross_entropy(logits, targets[s:s + 1024], reduction="none")
    return out


@torch.inference_mode()
def window_losses(model, ids: torch.Tensor, chunk: int, start: int = 0, inputs=None, save=()):
    """Per-position next-token loss over one window, streamed `chunk` tokens at a time.

    Same loop as JambaModel.forward (the patched forwards take no masks). `save` keeps, per chunk,
    the input of those layers on the CPU; a later call with start=i, inputs=saved[i] resumes there,
    so an ablation of layer i does not recompute layers 0..i-1 (identical to the baseline's)."""
    reset_state(model)
    layers = model.model.layers
    losses, saved = [], {i: [] for i in save}
    n = ids.numel()
    for c, s in enumerate(range(0, n - 1, chunk)):
        e = min(s + chunk, n - 1)  # predict ids[s+1 : e+1]
        h = model.model.embed_tokens(ids[s:e][None]) if start == 0 else inputs[c].to("cuda", non_blocking=True)
        for i in range(start, len(layers)):
            if i in saved:
                saved[i].append(h.to("cpu"))
            h = layers[i](h, attention_mask=None, position_ids=None, past_key_values=None, output_attentions=False,
                          output_router_logits=False, use_cache=False, cache_position=None)[0]
        losses.append(token_losses(model, model.model.final_layernorm(h)[0], ids[s + 1:e + 1]))
    reset_state(model)
    return (torch.cat(losses), saved) if save else torch.cat(losses)


@torch.inference_mode()
def native_losses(model, ids: torch.Tensor) -> torch.Tensor:
    """HF's own (unpatched) full-sequence forward, for verification only."""
    set_streaming(False)
    try:
        hidden = model.model(input_ids=ids[:-1][None], use_cache=False).last_hidden_state[0]
        return token_losses(model, hidden, ids[1:])
    finally:
        set_streaming(True)


# ----------------------------------------------------------------------------- experiments


def experiments() -> list[dict]:
    exps = [{"id": "baseline", "layers": []}]
    exps += [{"id": f"attention_L{i:02d}", "layers": [i]} for i in ATTN_LAYERS]
    exps.append({"id": "attention_" + "+".join(f"L{i:02d}" for i in ATTN_LAYERS), "layers": list(ATTN_LAYERS)})
    return exps


def attach(model, layers: list[int]) -> list:
    return [model.model.layers[i].self_attn.register_forward_hook(zero_branch) for i in layers]


def summarize(per_window: list[torch.Tensor], windows: list[torch.Tensor], duration: float, peak: float) -> dict:
    allpos = torch.cat(per_window)
    pos = torch.cat([torch.arange(1, w.numel(), device=allpos.device) for w in windows])
    buckets = {}
    for lo, hi in zip(BUCKETS[:-1], BUCKETS[1:]):
        sel = (pos >= lo) & (pos < hi)
        if sel.any():
            buckets[f"{lo}-{hi}"] = {"loss": allpos[sel].mean().item(), "tokens": int(sel.sum())}
    n_tok = allpos.numel()
    return {"loss": allpos.double().mean().item(), "tokens": n_tok, "duration": duration,
            "tokens_per_s": n_tok / duration, "peak_vram": peak, "buckets": buckets}


def run_length(model, windows: list[torch.Tensor], chunk: int) -> dict:
    """All experiments, window by window. The baseline saves the inputs of the attention layers;
    each ablation resumes at its first disabled layer. Duration/VRAM are per experiment."""
    exps = experiments()
    losses = {e["id"]: [] for e in exps}
    time_s = {e["id"]: 0.0 for e in exps}
    peak = {e["id"]: 0.0 for e in exps}
    for w in windows:
        saved = None
        for exp in exps:
            start = min(exp["layers"], default=0)
            handles = attach(model, exp["layers"])
            try:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                t0 = time.time()
                if saved is None:
                    out, saved = window_losses(model, w, chunk, save=ATTN_LAYERS)
                else:
                    out = window_losses(model, w, chunk, start=start, inputs=saved[start])
                torch.cuda.synchronize()
                time_s[exp["id"]] += time.time() - t0
                peak[exp["id"]] = max(peak[exp["id"]], torch.cuda.max_memory_allocated() / 2**30)
            finally:
                for h in handles:
                    h.remove()
                assert_no_hooks(model)
            losses[exp["id"]].append(out)
        del saved
    return {e["id"]: dict(summarize(losses[e["id"]], windows, time_s[e["id"]], peak[e["id"]]),
                          start_layer=min(e["layers"], default=0)) for e in exps}


def load_docs(max_tokens: int, tokenizer) -> list[dict]:
    manifest = json.loads((HERE / "data" / "long" / "manifest.json").read_text(encoding="utf-8"))
    docs = []
    for w in manifest["works"]:
        if not w["kept"]:
            continue
        text = (HERE / "data" / "long" / w["file"]).read_text(encoding="utf-8")
        ids = tokenizer(text, add_special_tokens=False)["input_ids"][:max_tokens]
        docs.append({"title": w["title"], "ids": torch.tensor(ids, dtype=torch.long)})
    return docs


def windows_for(docs, length: int) -> list[torch.Tensor]:
    """Same tokens at every length: each doc's first max_len tokens split into windows of `length`."""
    out = []
    for d in docs:
        ids = d["ids"]
        out += [ids[s:s + length].cuda() for s in range(0, ids.numel() - length + 1, length)]
    return out


# ----------------------------------------------------------------------------- verify / profile


@torch.inference_mode()
def verify_modules_fp32(model, length: int = 4096, chunk: int = 1000) -> None:
    """State carry is exact math: in fp32, one Mamba mixer / one attention module streamed in
    chunks must equal the same module's original full-sequence forward to fp32 precision."""
    import copy
    torch.manual_seed(0)
    x = torch.randn(1, length, model.config.hidden_size, device="cuda") * 0.5
    for name in ("model.layers.1.mamba", f"model.layers.{ATTN_LAYERS[0]}.self_attn"):
        mod = copy.deepcopy(model.get_submodule(name)).float()
        is_attn = name.endswith("self_attn")
        set_streaming(False)
        ref = mod(hidden_states=x)[0] if is_attn else mod(x)
        set_streaming(True)
        parts = []
        for s in range(0, length, chunk):
            o = mod(hidden_states=x[:, s:s + chunk])
            parts.append(o[0] if is_attn else o)
        del mod._stream
        got = torch.cat(parts, dim=1)
        rel = ((got - ref).abs().max() / ref.abs().max()).item()
        print(f"[verify] fp32 {name}: {length} tokens in chunks of {chunk}, max rel err {rel:.2e}")
        if rel > 1e-4:
            raise SystemExit(f"streamed {name} does not match its full forward")
        del mod
        torch.cuda.empty_cache()


def verify(model, docs, chunk: int) -> None:
    verify_modules_fp32(model)
    ids = docs[0]["ids"][:4096].cuda()  # largest native HF forward that fits next to other GPU apps
    for layers in ([], list(ATTN_LAYERS)):
        handles = attach(model, layers)
        try:
            ref = native_losses(model, ids)
            got = {c: window_losses(model, ids, c) for c in (chunk, 1000)}
        finally:
            for h in handles:
                h.remove()
        assert_no_hooks(model)
        for c, g in got.items():
            diff = (g.mean() - ref.mean()).abs().item()
            tok = (g - ref).abs().max().item()
            print(f"[verify] attn off={layers or '-'} chunk={c}: native {ref.mean():.6f} stream {g.mean():.6f} "
                  f"|Δmean| {diff:.2e} max|Δtoken| {tok:.2e}")
            if diff > 2e-3:
                raise SystemExit("streamed loss does not match HF's full forward")
    _, saved = window_losses(model, ids, chunk, save=ATTN_LAYERS)
    for layers in ([ATTN_LAYERS[-1]], list(ATTN_LAYERS)):
        handles = attach(model, layers)
        try:
            full = window_losses(model, ids, chunk)
            resumed = window_losses(model, ids, chunk, start=min(layers), inputs=saved[min(layers)])
        finally:
            for h in handles:
                h.remove()
        assert_no_hooks(model)
        diff = (full - resumed).abs().max().item()
        print(f"[verify] attn off={layers}: resumed from layer {min(layers)} vs full recompute, max|Δtoken| {diff:.2e}")
        if diff > 0:
            raise SystemExit("resuming from the saved layer input changed the result")
    print("[verify] OK")


def profile(model, docs, out_dir: Path) -> None:
    rows = []
    ids = docs[0]["ids"]

    def measure(mode, length, chunk, fn):
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        try:
            fn()
            torch.cuda.synchronize()
            dt = time.time() - t0
            row = {"mode": mode, "context_len": length, "chunk": chunk, "seconds": round(dt, 2),
                   "tokens_per_s": round(length / dt), "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3)}
        except torch.OutOfMemoryError:
            row = {"mode": mode, "context_len": length, "chunk": chunk, "seconds": None, "tokens_per_s": None,
                   "peak_vram_gib": "OOM"}
        print("[profile]", row)
        rows.append(row)
        return row

    for length in (4096, 8192, 16384, 32768):
        w = ids[:length].cuda()
        if measure("native_hf", length, None, lambda: native_losses(model, w))["peak_vram_gib"] == "OOM":
            break
    for chunk in (1024, 2048, 4096, 8192):
        measure("stream", 32768, chunk, lambda: window_losses(model, ids[:32768].cuda(), chunk))
    for length in (16384, 32768, 65536, 131072):
        measure("stream", length, 2048, lambda: window_losses(model, ids[:length].cuda(), 2048))
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "profile.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


# ----------------------------------------------------------------------------- main


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", choices=list(CHECKPOINTS), default="cpt")
    p.add_argument("--lengths", type=int, nargs="+", default=[16384, 32768, 65536, 131072])
    p.add_argument("--chunk", type=int, default=2048)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--out-dir", default=None)
    args = p.parse_args()

    out_dir = Path(args.out_dir or HERE / "results" / f"longctx_{args.checkpoint}_ckpt")
    path = CHECKPOINTS[args.checkpoint]
    tokenizer = load_tokenizer(path)
    model = load_model(path, tokenizer=tokenizer, torch_dtype="bfloat16", attn_implementation="sdpa", use_mamba_kernels=True,
                       use_cache=False, device="cuda")
    model.eval().requires_grad_(False)
    set_streaming(True)
    max_len = max(args.lengths)
    docs = load_docs(max_len, tokenizer)
    docs = [d for d in docs if d["ids"].numel() >= max_len]
    print(f"{len(docs)} docs x {max_len} tokens: {[d['title'] for d in docs]}")

    if args.verify:
        verify(model, docs, args.chunk)
        return 0
    if args.profile:
        profile(model, docs, out_dir)
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run_config.json").write_text(json.dumps({
        "checkpoint": args.checkpoint, "checkpoint_path": public_path(path), "lengths": args.lengths, "chunk": args.chunk,
        "docs": [{"title": d["title"], "tokens": d["ids"].numel()} for d in docs],
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name()}, indent=2, ensure_ascii=False))
    results = []
    for length in args.lengths:
        windows = windows_for(docs, length)
        res = run_length(model, windows, args.chunk)
        base = res["baseline"]["loss"]
        for exp in experiments():
            r = res[exp["id"]]
            row = {"experiment_id": exp["id"], "checkpoint": args.checkpoint.upper(), "context_len": length,
                   "disabled": "+".join(f"L{i}" for i in exp["layers"]) or "none", "baseline_loss": base,
                   "loss": r["loss"], "delta_loss": r["loss"] - base, "perplexity": math.exp(r["loss"]),
                   "evaluated_tokens": r["tokens"], "windows": len(windows), "eval_duration_s": r["duration"],
                   "tokens_per_s": r["tokens_per_s"], "peak_vram_gib": r["peak_vram"], "chunk": args.chunk,
                   "start_layer": r["start_layer"], "buckets": r["buckets"]}
            results.append(row)
            print(f"[{length:6d}] {exp['id']:22s} loss={r['loss']:.4f} Δ={row['delta_loss']:+.4f} "
                  f"tok={r['tokens']} {r['duration']:.0f}s (from layer {r['start_layer']}) "
                  f"vram={r['peak_vram']:.2f}GiB", flush=True)
            (out_dir / "results.json").write_text(json.dumps(results, indent=2))
            with open(out_dir / "results.csv", "w", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
                wr.writeheader()
                wr.writerows(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
