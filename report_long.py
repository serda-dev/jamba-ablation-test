"""Tables and plots for run_long_context.py results.

    python ablation/report_long.py   ->  results/summary_long.md, results/plots/longctx_*.png
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
PLOTS = RESULTS / "plots"
# first three slots of the palette validated for report.py, same order
EXP_COLORS = {"attention_L07": "#257de0", "attention_L21": "#f47230", "attention_L07+L21": "#00b894"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def klabel(n: int) -> str:
    return f"{n // 1024}k"


def style(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.axhline(0, color=INK2, linewidth=0.8)


def plot_lengths(rows, ckpt, out):
    lengths = sorted({r["context_len"] for r in rows})
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    style(ax)
    for exp, color in EXP_COLORS.items():
        ys = [next(r["delta_loss"] for r in rows if r["context_len"] == n and r["experiment_id"] == exp) for n in lengths]
        ax.plot(lengths, ys, color=color, linewidth=2, marker="o", markersize=8, markeredgecolor="white")
        ax.annotate(f"{exp.replace('attention_', '')}  {ys[-1]:+.3f}", (lengths[-1], ys[-1]), xytext=(8, 0),
                    textcoords="offset points", va="center", color=INK, fontsize=9)
    ax.set_xscale("log", base=2)
    ax.set_xticks(lengths, [klabel(n) for n in lengths])
    ax.set_xlim(lengths[0] * 0.85, lengths[-1] * 1.9)
    ax.set_xlabel("Context length (tokens per window)")
    ax.set_ylabel("Δ loss vs baseline (nats/token)")
    ax.set_title(f"{ckpt} checkpoint: attention removed, same tokens at every context length",
                 loc="left", color=INK, fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_buckets(rows, ckpt, out):
    n = max(r["context_len"] for r in rows)
    sel = {r["experiment_id"]: r for r in rows if r["context_len"] == n}
    base = sel["baseline"]["buckets"]
    keys = list(base)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    style(axes[0])
    axes[0].plot(range(len(keys)), [base[k]["loss"] for k in keys], color=INK2, linewidth=2, marker="o", markersize=8,
                 markeredgecolor="white")
    axes[0].set_title(f"Baseline loss by position ({klabel(n)} windows)", loc="left", color=INK, fontweight="bold")
    axes[0].set_ylabel("loss (nats/token)")
    style(axes[1])
    width = 0.8 / len(EXP_COLORS)
    for i, (exp, color) in enumerate(EXP_COLORS.items()):
        b = sel[exp]["buckets"]
        axes[1].bar([j + (i - 1) * width for j in range(len(keys))], [b[k]["loss"] - base[k]["loss"] for k in keys],
                    width=width - 0.02, color=color, edgecolor="white", linewidth=1, label=exp.replace("attention_", ""))
    axes[1].legend(frameon=False)
    axes[1].set_title("Δ loss when attention is removed, by position", loc="left", color=INK, fontweight="bold")
    axes[1].set_ylabel("Δ loss (nats/token)")
    for ax in axes:
        ax.set_xticks(range(len(keys)), [f"{klabel(int(k.split('-')[0])) if k != '0-1024' else '0'}–{klabel(int(k.split('-')[1]))}"
                                          for k in keys])
        ax.set_xlabel("Token position inside the window")
    fig.suptitle(f"{ckpt} checkpoint", x=0.01, ha="left", color=INK, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_profile(rows, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    series = {"native_hf": ("HF full-sequence forward", "#f47230"), "stream": ("streamed, chunk 2048", "#257de0")}
    for mode, (label, color) in series.items():
        pts = [r for r in rows if r["mode"] == mode and (mode == "native_hf" or r["chunk"] == "2048")]
        ok = [r for r in pts if r["peak_vram_gib"] != "OOM"]
        xs = [int(r["context_len"]) for r in ok]
        axes[0].plot(xs, [float(r["peak_vram_gib"]) for r in ok], color=color, linewidth=2, marker="o", markersize=8,
                     markeredgecolor="white", label=label)
        axes[1].plot(xs, [float(r["tokens_per_s"]) for r in ok], color=color, linewidth=2, marker="o", markersize=8,
                     markeredgecolor="white", label=label)
        for r in pts:
            if r["peak_vram_gib"] == "OOM":
                axes[0].annotate(f"OOM at {klabel(int(r['context_len']))}", (xs[-1], float(ok[-1]["peak_vram_gib"])),
                                 xytext=(10, 6), textcoords="offset points", color=INK, fontsize=9)
    xs = sorted({int(r["context_len"]) for r in rows})
    for ax, title, ylabel in ((axes[0], "Peak VRAM", "GiB"), (axes[1], "Throughput", "tokens / s")):
        style(ax)
        ax.set_xscale("log", base=2)
        ax.set_xticks(xs, [klabel(x) for x in xs])
        ax.set_xlabel("Context length")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", color=INK, fontweight="bold")
        ax.legend(frameon=False)
    axes[0].axhline(8188 / 1024, color=INK2, linewidth=0.8, linestyle="--")
    axes[0].annotate("8 GB card", (xs[0], 8188 / 1024), xytext=(0, -12), textcoords="offset points", color=INK2, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main():
    PLOTS.mkdir(parents=True, exist_ok=True)
    md = ["# Long-context attention ablation", "",
          "Δ loss = loss with the attention layer(s) zeroed − baseline, on the same tokens. Mamba layers untouched.", ""]
    for run in sorted(RESULTS.glob("longctx_*_ckpt")):
        ckpt = run.name.split("_")[1].upper()
        prof = run / "profile.csv"
        if prof.exists():
            rows = list(csv.DictReader(prof.open()))
            plot_profile(rows, PLOTS / f"{run.name}_profile.png")
            md += [f"## {ckpt}: VRAM / speed profile", "", "| mode | context | chunk | s | tok/s | peak VRAM GiB |",
                   "|---|---:|---:|---:|---:|---:|"]
            md += [f"| {r['mode']} | {klabel(int(r['context_len']))} | {r['chunk'] or '-'} | {r['seconds'] or '-'} | "
                   f"{r['tokens_per_s'] or '-'} | {r['peak_vram_gib']} |" for r in rows]
            md += ["", f"![profile](plots/{run.name}_profile.png)", ""]
        res = run / "results.json"
        if not res.exists():
            continue
        rows = json.loads(res.read_text())
        plot_lengths(rows, ckpt, PLOTS / f"{run.name}_lengths.png")
        plot_buckets(rows, ckpt, PLOTS / f"{run.name}_buckets.png")
        md += [f"## {ckpt} checkpoint", "", "| context | experiment | loss | Δ loss | ppl | tokens | s | tok/s | peak VRAM GiB |",
               "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
        md += [f"| {klabel(r['context_len'])} | {r['experiment_id']} | {r['loss']:.4f} | {r['delta_loss']:+.4f} | "
               f"{r['perplexity']:.2f} | {r['evaluated_tokens']:,} | {r['eval_duration_s']:.0f} | {r['tokens_per_s']:.0f} | "
               f"{r['peak_vram_gib']:.2f} |" for r in rows]
        n = max(r["context_len"] for r in rows)
        sel = {r["experiment_id"]: r for r in rows if r["context_len"] == n}
        md += ["", f"Δ loss by token position at {klabel(n)}:", "",
               "| position | baseline | " + " | ".join(EXP_COLORS) + " |", "|---|---:|" + "---:|" * len(EXP_COLORS)]
        for k, b in sel["baseline"]["buckets"].items():
            md.append(f"| {k} | {b['loss']:.4f} | " + " | ".join(f"{sel[e]['buckets'][k]['loss'] - b['loss']:+.4f}"
                                                                for e in EXP_COLORS) + " |")
        md += ["", f"![lengths](plots/{run.name}_lengths.png)", "", f"![buckets](plots/{run.name}_buckets.png)", ""]
    (RESULTS / "summary_long.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("wrote", (RESULTS / "summary_long.md").relative_to(HERE.parent))


if __name__ == "__main__":
    main()
