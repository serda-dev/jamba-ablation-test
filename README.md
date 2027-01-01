# Jamba2-3B-Turkish architecture ablation (inference only)

Measures how much validation loss rises when one component of the CPT or SFT
checkpoint is disabled at inference time. No training, no gradients, no weight
changes: components are disabled by PyTorch forward hooks that are removed
after every experiment.

## Layout requirement

The scripts reuse loading, tokenization and data code instead of copying it, so
this repository must be checked out as the `ablation/` folder of
[mamba-turkish-cptraining](https://github.com/serda-dev/mamba-turkish-cptraining)
(branch `jamba-cpt`, imports `src.model.load` and `src.data.tokenize_pack`), with
the `jamba-sft` repository as a sibling of that checkout (override with
`JAMBA_SFT_REPO`). Checkpoint paths are not stored in the repository: set
`JAMBA_CPT_PATH` / `JAMBA_SFT_PATH` to the local checkpoint folders (see
`checkpoints.py`). Result files record only the HF cache snapshot name or the
folder name, never the full local path.

```bash
git clone -b jamba-cpt https://github.com/serda-dev/mamba-turkish-cptraining mamba-cpt-tr
git clone https://github.com/serda-dev/jamba-ablation-test mamba-cpt-tr/ablation
```

## Files

| file | purpose |
|---|---|
| `environment.yml`, `setup_env.sh` | conda env `jamba_ablation` (torch 2.5.1+cu121, mamba-ssm 2.2.4, causal-conv1d 1.5.0.post8, triton 3.1.0, transformers 4.57.6) |
| `checkpoints.py` | local paths of the CPT (`serda-dev/Jamba2-3B-Turkish@9524af9e`) and SFT (`linguai/Jamba2-3B-Turkish-SFT-v1`) checkpoints |
| `smoke_test.py` | CUDA, Mamba kernels, tokenizer, checkpoint load, forward pass |
| `inspect_architecture.py` | layer / module / type / parameter table from the real `JambaForCausalLM` class |
| `prepare_eval_data.py` | builds the frozen validation sets in `data/` (git-ignored, deterministic, SHA-256 in `data/manifest.json`) |
| `run_ablation.py` | baseline + attention / mamba / MLP / whole-layer ablations, `--verify` hook checks |
| `run_all.sh` | full sweep: 2 checkpoints x 2 validation sets, then `report.py` |
| `report.py` | `results/all_results.csv`, `results/summary.md`, plots in `results/plots/` |
| `REPORT.md` | technical report |
| `prepare_long_data.py` | long Turkish texts from Wikisource (≥131072 tokens each) into `data/long/` |
| `run_long_context.py` | attention-only ablation (L7, L21, both) at 16k–128k context with a streamed Mamba/attention forward that fits in 8 GB; `--verify`, `--profile` |
| `run_long_all.sh` | verify + profile + CPT and SFT long-context runs, then `report_long.py` |
| `report_long.py` | `results/summary_long.md`, long-context plots |
| `REPORT_LONG.md` | long-context technical report |

## Run

```bash
bash ablation/setup_env.sh                    # once
conda activate jamba_ablation
export JAMBA_CPT_PATH=/path/to/Jamba2-3B-Turkish-snapshot JAMBA_SFT_PATH=/path/to/Jamba2-3B-Turkish-SFT-v1
python ablation/smoke_test.py --checkpoint cpt
python ablation/inspect_architecture.py --checkpoint cpt
python ablation/prepare_eval_data.py
python ablation/run_ablation.py --checkpoint cpt --dataset cpt --verify --limit 8
PY=python bash ablation/run_all.sh            # ~5 h on an RTX 4060 Laptop (8 GB)
```

`run_ablation.py` imports the CPT repo's `src.model.load` (model/tokenizer) and
`src.data.tokenize_pack.pack_and_tokenize` (CPT packing), and loads jamba-sft's
`src/data/format_converter.py` and `src/data/chat_template.py` by file path
(SFT prompt masking). The jamba-sft checkout path is set in `run_ablation.py`
and `prepare_eval_data.py` (`SFT_REPO`).

## Where the hooks act

Each decoder layer is pre-norm: `h = x + mixer(input_layernorm(x))`, then
`out = h + feed_forward(pre_ff_layernorm(h))`.

- attention / mamba: the output of `self_attn` / `mamba` (the residual branch) is set to zero.
- mlp: the output of `feed_forward` is set to zero.
- layer: the decoder layer returns its input hidden state unchanged.

The residual stream, both RMSNorms of the layer and all other layers run as usual.
`--verify` checks that pass-through hooks give a bit-identical loss, that
zeroing mixer + MLP equals the layer bypass, that `out - x == ffn(norm(x))` when
the mixer is zeroed, that the loss equals HF's built-in loss, and that the
baseline is bit-identical after the hooks are removed. Every run also re-runs
the baseline at the end (`baseline_rerun_drift` in `run_config.json`).
