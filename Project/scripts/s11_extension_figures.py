"""Figures and tables for the extensions (s8 router K, s9 slotting v2, s10 batching)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from whrl import config as C

out = []
# ---------------------------------------------------------------- router K
k = json.load(open(C.RESULTS / "routing_k_study.json"))
df = pd.DataFrame(k["rows"])
df["config"] = df.net + " @ K=" + df.K.astype(str)
g = df.groupby("config", sort=False)[["greedy gap%", "best-of-16 gap%", "greedy ms/wave"]].mean()
piv = df.pivot_table(index="config", columns="layout", values="greedy gap%", sort=False)[list(C.LAYOUT_FILES)]
tab = pd.concat([piv, g], axis=1).round(1)
tab.columns = [f"{c} greedy gap%" for c in C.LAYOUT_FILES] + ["mean greedy gap%", "mean best-of-16 gap%", "greedy ms/wave"]
out.append("### G. Routing agent: candidate limit K (gap to exact optimum %, 400 test waves)\n\n" + tab.to_markdown())
fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.plot(range(len(g)), g["greedy gap%"], "o-", label="greedy")
ax.plot(range(len(g)), g["best-of-16 gap%"], "s-", label="best of 16")
ax.set_xticks(range(len(g))); ax.set_xticklabels([c.replace("fine-tuned", "FT") for c in g.index], rotation=20, ha="right", fontsize=8)
ax.set_ylabel("mean gap to optimum (%)"); ax.legend(); ax.set_title("Raising K needs retraining: only the fine-tuned K=6 net gains")
plt.tight_layout(); plt.savefig(C.FIGS / "routing_k_study.png", dpi=140); plt.close()

# ---------------------------------------------------------------- slotting v2
s = json.load(open(C.RESULTS / "slotting_v2_results.json"))
t = pd.DataFrame({n: {m: v["reduction_%"] for m, v in r.items()} for n, r in s["test"].items()}).round(1)
t = t.drop(index="base")
out.append("### H. Slotting policies v1 / v2 (multi-swap, longer) / v3 (+ soft-Q reward): route reduction vs provided "
           "layout (%), real Aug-Oct waves, soft-Q router\n\n" + t.to_markdown())
seeds = C.RESULTS / "slotting_seeds.json"
if seeds.exists():
    sd = json.load(open(seeds))
    st = pd.DataFrame({n: {m: f"{v['mean']:.1f} +- {v['std']:.1f}" for m, v in r.items()} for n, r in sd.items()})
    out.append("### I. Large budget (1,000 evaluations), 3 SA seeds: mean +- std reduction (%), real Aug-Oct waves\n\n"
               + st.to_markdown())

# ---------------------------------------------------------------- batching
b = json.load(open(C.RESULTS / "batching_summary.json"))
rows = []
for n, r in b["summary"].items():
    for m, v in r.items():
        rows.append({"layout": n, "method": m, "carts/day": v["carts_per_day"], "km/day (soft-Q, 1 LU = 1 dm)":
                     v["softq_total_per_day"] / 1e4, "vs historical %": v["vs_historical_%"]})
bt = pd.DataFrame(rows)
p = bt.pivot(index="method", columns="layout", values="vs historical %").loc[
    ["Historical", "FCFS", "Seed", "RL greedy", "RL best-of-8"], list(C.LAYOUT_FILES)].round(1)
cc = bt.groupby("method")["carts/day"].mean().round(1)
p["carts/day"] = cc
out.append(f"### J. Order batching: walking saved vs the warehouse's historical waves (%), {b['test_days']} Aug-Oct days, "
           "every cart routed by soft-Q\n\n" + p.to_markdown())
fig, ax = plt.subplots(figsize=(7, 3.6))
meths = ["FCFS", "Seed", "RL greedy"]
x = np.arange(len(C.LAYOUT_FILES))
for i, m in enumerate(meths):
    ax.bar(x + (i - 1) * 0.27, p.loc[m, list(C.LAYOUT_FILES)], 0.27, label=m,
           color={"FCFS": "#bbb", "Seed": "#888", "RL greedy": "#2b6cb0"}[m])
ax.axhline(0, c="k", lw=.7)
ax.set_xticks(x); ax.set_xticklabels(list(C.LAYOUT_FILES)); ax.set_ylabel("walking saved vs historical waves (%)")
ax.set_title("RL batching saves 5-8% walking over the warehouse's own waves"); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(C.FIGS / "batching.png", dpi=140); plt.close()

txt = "\n\n".join(out) + "\n"
(C.RESULTS / "tables_extensions.md").write_text(txt, encoding="utf-8")
print(txt)
