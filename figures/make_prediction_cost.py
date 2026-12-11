"""Draw figures/prediction_cost.png for README.md: what a prediction costs with each trained model, next to its accuracy.

    ~/venvs/cs423/bin/python make_prediction_cost.py      (from this folder)

One row per model, four panels on linear scales, so a bar twice as long is twice the cost:
- Test accuracy: recomputed from ../sweeps/probs/, as ../sweeps/summarize.py --final does: the mean of the 3 seeds.
- Milliseconds per post in batches (the time for all the test posts, divided by their number), milliseconds for one
  post alone, and GPU memory for the weights. Both times are per post and share one scale, so they can be compared.
  ../benchmark/benchmark_results.json, written by ../benchmark/Inference benchmark.ipynb (one trained run per model,
  RTX 5070 Ti, plain PyTorch). Each model is in its fastest form that kept its accuracy: LoRA merged into W, except
  for the two 4-bit models, where a merge loses the adapter.
Same style as make_all_results.py.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, MultipleLocator
from sklearn.datasets import fetch_20newsgroups

HERE = Path(__file__).resolve().parent
PROBS = HERE.parent / "sweeps" / "probs"
RESULTS = HERE.parent / "benchmark" / "benchmark_results.json"
OUT = HERE / "prediction_cost.png"

# Colors from a validated palette, light chart surface (the same one as make_all_results.py)
SURFACE, INK, INK_2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
COLOR = "#2a78d6"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 9, "text.color": INK, "axes.labelcolor": INK_2, "axes.titlesize": 9,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK,
})

# One row per model, top to bottom: the label on the graph, its name in benchmark_results.json, the form whose speed
# is drawn, its run name and epoch rule in probs/, and its height on the graph (a gap separates the two families).
MODELS = [
    ("RoBERTa, fine-tuned", "RoBERTa-base, fine-tuned", "as trained", "r_lr2e-5", "acc", 0),
    ("RoBERTa, LoRA", "RoBERTa-base, LoRA", "merged into W", "lora_lr5e-4", "acc", 1),
    ("RoBERTa, distilled", "RoBERTa-base, distilled", "as trained", "kd_frozen_lr_oof_T1_a0.5", "acc", 2),
    ("Qwen 4B, LoRA (16-bit)", "Qwen3-Embedding-4B, LoRA (bfloat16)", "merged into W", "qwen_lora_lr1e-4", "last", 3.5),
    ("Qwen 4B, QLoRA (4-bit)", "Qwen3-Embedding-4B, QLoRA (4-bit)", "LoRA beside W", "qwen4b_qlora_lr1e-4", "last", 4.5),
    ("Qwen 8B, QLoRA (4-bit)", "Qwen3-Embedding-8B, QLoRA (4-bit)", "LoRA beside W", "qwen8b_qlora_lr1e-4", "last", 5.5),
]

s = fetch_20newsgroups(subset="test", remove=("headers", "footers", "quotes"))
y_test = np.array([t for d, t in zip(s.data, s.target) if len(d) > 0])
bench = {(r["model"], r["variant"]): r for r in json.loads(RESULTS.read_text())["rows"]}

rows = []   # (label, height, accuracy, ms per post in batches, ms for one post alone, GB)
for label, name, form, run, rule, height in MODELS:
    probs = [np.load(f) for f in sorted(PROBS.glob(f"{run}_seed*_{rule}_test.npy"))]
    assert len(probs) == 3, (run, len(probs))
    accuracy = float(np.mean([(p.argmax(axis=1) == y_test).mean() * 100 for p in probs]))
    b = bench[(name, form)]
    rows.append((label, height, accuracy, 1000 / b["posts_per_second"], b["latency_ms_median"], b["weights_gb"]))
    print(f"{label:24s} {accuracy:.2f} | {rows[-1][3]:6.2f} ms per post in batches | {rows[-1][4]:6.1f} ms alone | {rows[-1][5]:.2f} GB")

heights = [r[1] for r in rows]
# The panels: title, the column of rows, how to write a value, and whether it's drawn as a bar from zero
PANELS = [
    ("Test accuracy (%)", 2, lambda v: f"{v:.2f}", False),
    ("Time per post (ms),\nin batches", 3, lambda v: f"{v:.1f}" if v < 10 else f"{v:.0f}", True),
    ("Time per post (ms),\none at a time", 4, lambda v: f"{v:.0f}", True),
    ("GPU memory for\nthe weights (GB)", 5, lambda v: f"{v + 1e-9:.1f}", True),   # 5.25 is written 5.3, as in the README
]
fig, axes = plt.subplots(1, 4, figsize=(10.8, 2.9), sharey=True, gridspec_kw={"wspace": 0.14})
for ax, (title, column, fmt, is_bar) in zip(axes, PANELS):
    values = [r[column] for r in rows]
    if is_bar:      # a cost: a bar from zero, so its length is the cost
        ax.barh(heights, values, height=0.56, color=COLOR, zorder=3)
        if column in (3, 4):                          # the two times share a scale: the longer of the two sets it
            values_for_scale = [r[3] for r in rows] + [r[4] for r in rows]
        else:
            values_for_scale = values
        ax.set_xlim(0, max(values_for_scale) * 1.24)  # room for the number after the longest bar
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    else:           # accuracy doesn't start at zero, so it's a position, not a length
        ax.scatter(values, heights, s=46, color=COLOR, edgecolor=SURFACE, linewidth=1.0, zorder=3)
        ax.set_xlim(72, 81.3)
        ax.xaxis.set_major_locator(MultipleLocator(2))
    for v, h in zip(values, heights):
        ax.annotate(fmt(v), (v, h), xytext=(6 if not is_bar else 4, 0), textcoords="offset points", ha="left",
                    va="center", color=INK, fontsize=8.5, zorder=5,
                    bbox=dict(boxstyle="square,pad=0.1", fc=SURFACE, ec="none"))   # hides the grid line behind a number
    ax.set_title(title, loc="left", color=INK_2)
    ax.tick_params(axis="both", which="both", length=0)
    ax.grid(False, axis="y")
axes[0].set_yticks(heights, [r[0] for r in rows])
axes[0].set_ylim(max(heights) + 0.6, -0.6)            # first model at the top

fig.savefig(OUT, dpi=200, bbox_inches="tight")
print("wrote", OUT)
