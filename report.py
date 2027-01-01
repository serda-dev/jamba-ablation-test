#!/usr/bin/env python3
"""Rank ablation results and draw comparison plots.

Reads ablation/results/<run>/results.json for every non-pilot run and writes
  results/all_results.csv          every experiment of every run
  results/summary.md               ranked tables per run
  results/plots/<run>_delta.png    delta loss per layer: mixer / MLP / whole layer
  results/plots/<run>_top.png      baseline vs ablation loss, most harmful components
  results/plots/cpt_vs_sft_<dataset>.png   CPT vs SFT checkpoint, same dataset

    python ablation/report.py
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
# Validated default categorical slots 1 and 2 (light surface).
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = {"mamba": BLUE, "attention": ORANGE, "CPT": BLUE, "SFT": ORANGE}

plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "figure.dpi": 130})


def load_runs() -> dict[str, list[dict]]:
    runs = {}
    for path in sorted(RESULTS.glob("*/results.json")):
        if not path.parent.name.startswith("pilot"):
            runs[path.parent.name] = json.loads(path.read_text())
    return runs


def symlog(ax, rows) -> None:
    """Deltas span ~1e-3 to >1 nats; symlog keeps small effects readable and signs visible."""
    ax.set_yscale("symlog", linthresh=0.01)
    ax.axhline(0, color=INK2, linewidth=0.8)


def bars(ax, rows, color_of) -> None:
    xs = [r["layer_index"] for r in rows]
    ys = [r["delta_loss"] for r in rows]
    ax.bar(xs, ys, width=0.75, color=[color_of(r) for r in rows], edgecolor="white", linewidth=1)
    ax.set_xticks(range(0, 28, 1 if len(xs) > 14 else 2))
    ax.set_xlim(-0.8, 27.8)
    symlog(ax, rows)


def plot_delta(name: str, rows: list[dict]) -> None:
    by = {k: [r for r in rows if r["disabled_component"] == k] for k in ("attention", "mamba", "mlp", "layer")}
    mixer = sorted(by["attention"] + by["mamba"], key=lambda r: r["layer_index"])
    fig, axes = plt.subplots(3, 1, figsize=(10, 8.5), sharex=True)
    bars(axes[0], mixer, lambda r: COLORS[r["disabled_component"]])
    axes[0].set_title("Mixer zeroed (Mamba / Attention)", loc="left")
    axes[0].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE, label="Mamba"),
                            plt.Rectangle((0, 0), 1, 1, color=ORANGE, label="Attention")],
                   frameon=False, loc="upper right")
    bars(axes[1], by["mlp"], lambda r: BLUE)
    axes[1].set_title("MLP (feed_forward) zeroed", loc="left")
    bars(axes[2], by["layer"], lambda r: ORANGE if r["layer_index"] in {x["layer_index"] for x in by["attention"]} else BLUE)
    axes[2].set_title("Whole decoder layer bypassed (orange = attention layer)", loc="left")
    for ax in axes:
        ax.set_ylabel("Δ loss (nats, symlog)")
    axes[2].set_xlabel("Layer index")
    base = rows[0]
    fig.suptitle(f"{name}: baseline loss {base['baseline_loss']:.4f} (ppl {base['baseline_perplexity']:.2f}), "
                 f"{base['evaluated_tokens']:,} tokens", x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(PLOTS / f"{name}_delta.png")
    plt.close(fig)


def plot_top(name: str, rows: list[dict], k: int = 20) -> None:
    """Lollipop: each stem runs from the baseline loss to the loss with the component disabled."""
    ab = sorted([r for r in rows if r["disabled_component"] != "none"], key=lambda r: -r["delta_loss"])[:k][::-1]
    base = rows[0]["baseline_loss"]
    color = {"mamba": BLUE, "attention": ORANGE, "mlp": "#00b894", "layer": "#6a4ce2"}
    fig, ax = plt.subplots(figsize=(8, 0.3 * k + 1.3))
    for y, r in enumerate(ab):
        ax.plot([base, r["ablation_loss"]], [y, y], color=color[r["disabled_component"]], linewidth=2)
        ax.plot(r["ablation_loss"], y, "o", markersize=8, color=color[r["disabled_component"]],
                markeredgecolor="white", markeredgewidth=1.5)
        ax.text(r["ablation_loss"], y, f"  +{r['delta_loss']:.3f}", va="center", color=INK2, fontsize=8)
    ax.axvline(base, color=INK, linewidth=1.2, linestyle="--")
    ax.text(base, len(ab) - 0.3, f" baseline {base:.3f}", color=INK, va="bottom")
    ax.set_yticks(range(len(ab)), [r["experiment_id"] for r in ab])
    ax.set_ylim(-0.7, len(ab) + 0.3)
    ax.set_xlim(base - 0.05 * (ab[-1]["ablation_loss"] - base), ab[-1]["ablation_loss"] + 0.15 * (ab[-1]["ablation_loss"] - base))
    ax.set_xlabel("Validation loss (nats/token)")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"{name}: baseline vs ablation loss, top {k} most harmful", loc="left")
    present = [n for n in color if any(r["disabled_component"] == n for r in ab)]
    ax.legend(handles=[plt.Line2D([], [], color=color[n], marker="o", linewidth=2, label=n) for n in present],
              frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(PLOTS / f"{name}_top.png")
    plt.close(fig)


def plot_cpt_vs_sft(runs: dict[str, list[dict]], dataset: str) -> None:
    pair = {ck: runs.get(f"{ck.lower()}_ckpt__{dataset}_val") for ck in ("CPT", "SFT")}
    if not all(pair.values()):
        return
    fig, axes = plt.subplots(3, 1, figsize=(10, 8.5), sharex=True)
    panels = [("Mixer zeroed", ("attention", "mamba")), ("MLP zeroed", ("mlp",)), ("Layer bypassed", ("layer",))]
    for ax, (title, kinds) in zip(axes, panels):
        for off, ck in ((-0.2, "CPT"), (0.2, "SFT")):
            rows = sorted([r for r in pair[ck] if r["disabled_component"] in kinds], key=lambda r: r["layer_index"])
            ax.bar([r["layer_index"] + off for r in rows], [r["delta_loss"] for r in rows], width=0.38,
                   color=COLORS[ck], edgecolor="white", linewidth=1, label=f"{ck} checkpoint")
        ax.set_title(title, loc="left")
        ax.set_ylabel("Δ loss (nats, symlog)")
        symlog(ax, None)
        ax.set_xticks(range(28))
    axes[0].legend(frameon=False, loc="upper right")
    axes[2].set_xlabel("Layer index (attention layers: 7, 21)")
    fig.suptitle(f"CPT vs SFT checkpoint on the {dataset.upper()} validation set", x=0.01, ha="left",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(PLOTS / f"cpt_vs_sft_{dataset}_val.png")
    plt.close(fig)


def table(rows: list[dict]) -> str:
    out = ["| rank | experiment | component | layer | ablation loss | Δ loss | ppl |", "|---:|---|---|---:|---:|---:|---:|"]
    for i, r in enumerate(rows, 1):
        out.append(f"| {i} | {r['experiment_id']} | {r['disabled_component']} | {r['layer_index']} | "
                   f"{r['ablation_loss']:.4f} | {r['delta_loss']:+.4f} | {r['perplexity']:.2f} |")
    return "\n".join(out)


def main() -> None:
    PLOTS.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    all_rows = [{"run": name, **r} for name, rows in runs.items() for r in rows]
    with open(RESULTS / "all_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["run"] + list(all_rows[0].keys())[1:])
        writer.writeheader()
        writer.writerows(all_rows)

    md = ["# Ablation summary", "", "Δ loss = ablation_loss − baseline_loss (nats/token). Positive = worse without the component.", ""]
    for name, rows in runs.items():
        plot_delta(name, rows)
        plot_top(name, rows)
        base = rows[0]
        ab = [r for r in rows if r["disabled_component"] != "none"]
        md += [f"## {name}", "",
               f"Baseline loss {base['baseline_loss']:.4f}, perplexity {base['baseline_perplexity']:.3f}, "
               f"{base['evaluated_tokens']:,} evaluated tokens, {len(ab)} ablations.", ""]
        for kind in ("attention", "mamba", "mlp", "layer"):
            ks = [r for r in ab if r["disabled_component"] == kind]
            ks_sorted = sorted(ks, key=lambda r: r["delta_loss"])
            mean = sum(r["delta_loss"] for r in ks) / len(ks)
            md.append(f"- **{kind}** ({len(ks)}): mean Δ {mean:+.4f}, max Δ {ks_sorted[-1]['delta_loss']:+.4f} "
                      f"(L{ks_sorted[-1]['layer_index']}), min Δ {ks_sorted[0]['delta_loss']:+.4f} (L{ks_sorted[0]['layer_index']})")
        md += ["", "### Most harmful (top 15)", "", table(sorted(ab, key=lambda r: -r["delta_loss"])[:15]), "",
               "### Least harmful (bottom 15)", "", table(sorted(ab, key=lambda r: r["delta_loss"])[:15]), "",
               f"![delta](plots/{name}_delta.png)", "", f"![top](plots/{name}_top.png)", ""]
    for dataset in ("cpt", "sft"):
        plot_cpt_vs_sft(runs, dataset)
        if (PLOTS / f"cpt_vs_sft_{dataset}_val.png").exists():
            md += [f"## CPT vs SFT on {dataset}_val", "", f"![cmp](plots/cpt_vs_sft_{dataset}_val.png)", ""]
    (RESULTS / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {(RESULTS / 'summary.md').relative_to(HERE.parent)} and {len(list(PLOTS.glob('*.png')))} plots for {len(runs)} runs")


if __name__ == "__main__":
    main()
