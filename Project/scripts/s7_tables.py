"""Compute the summary tables quoted in REPORT.md from the result files."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd

from whrl import config as C

t = pd.read_csv(C.RESULTS / "eval_layout_router.csv")
piv = t.pivot(index="layout", columns="router", values="mean")
L = list(C.LAYOUT_FILES)
out = []

# Table A: routing on the provided layouts
R = ["S-shape", "Largest-gap", "Nearest-neighbour", "Soft-Q (greedy)"]
a = piv.loc[L, R].round(0).astype(int)
best_h = piv.loc[L, R[:3]].min(1)
a["Soft-Q vs best heuristic"] = ((piv.loc[L, "Soft-Q (greedy)"] / best_h - 1) * 100).round(1).astype(str) + "%"
out.append("### A. Mean route length (LU) on Aug-Oct test waves, provided layouts\n\n" + a.to_markdown())

# Table B: gap to optimum
g = pd.read_csv(C.RESULTS / "eval_gap_to_optimum.csv").set_index("layout")
cols = {f"{r} gap% (exact subset)": r for r in R + ["Soft-Q (best of 16)"]}
b = g.loc[L + ["Historical (as picked)"], list(cols)].rename(columns=cols).round(1)
b.insert(0, "share solved exactly", (g.loc[b.index, "share_exact"] * 100).round(0).astype(int).astype(str) + "%")
b["OR-Tools (large waves) vs best known"] = g.loc[b.index, "OR-Tools gap% (large waves, vs best known)"].round(1)
out.append("### B. Gap to the exact optimum (%), 400 sampled test waves; exact subset = waves with <= 16 item groups\n\n"
           + b.to_markdown())

# Table C: slotting on real test waves, Soft-Q router
M = ["RL-greedy", "RL-best-of-9", "SA-10", "SA-100", "SA-1000", "RL-proposal-HC-100", "Uniform-HC-100", "RL+SA-100"]
evals = {"RL-greedy": 0, "RL-best-of-9": 9, "SA-10": 10, "SA-100": 100, "SA-1000": 1000,
         "RL-proposal-HC-100": 100, "Uniform-HC-100": 100, "RL+SA-100": 109}
rows = {}
for n in L:
    base = piv.loc[n, "Soft-Q (greedy)"]
    rows[n] = {m: round((1 - piv.loc[f"{n} + {m}", "Soft-Q (greedy)"] / base) * 100, 1) for m in M}
c = pd.DataFrame(rows).T
c.columns = [f"{m} ({evals[m]})" for m in M]
out.append("### C. Route length reduction vs the provided layout (%), real Aug-Oct waves, Soft-Q router "
           "(layout evaluations in brackets; Hybrid was not used in PPO training)\n\n" + c.to_markdown())

# Table D: slotting vs routing decomposition
rows = []
for n in L:
    base = piv.loc[n, "S-shape"]
    rows.append({"start layout": n, "base + S-shape (LU)": round(base),
                 "routing only: Soft-Q": f"{(1 - piv.loc[n, 'Soft-Q (greedy)'] / base) * 100:.1f}%",
                 "slotting only: SA-1000 + S-shape": f"{(1 - piv.loc[f'{n} + SA-1000', 'S-shape'] / base) * 100:.1f}%",
                 "both": f"{(1 - piv.loc[f'{n} + SA-1000', 'Soft-Q (greedy)'] / base) * 100:.1f}%"})
out.append("### D. Where the savings come from (reduction vs the same layout routed by S-shape)\n\n"
           + pd.DataFrame(rows).to_markdown(index=False))

ref = piv.loc["Random", "S-shape"]
best = piv.loc[[i for i in piv.index if i != "Historical (as picked)"]].stack().idxmin()
out.append(f"Best combination overall: **{best[0]} with {best[1]}**, {piv.loc[best]:.0f} LU, "
           f"{(1 - piv.loc[best] / ref) * 100:.1f}% shorter than Random + S-shape ({ref:.0f} LU).")

# Table E: sensitivity
s = json.load(open(C.RESULTS / "eval_summary.json"))
rows = []
for k, v in s["sensitivity"].items():
    m = v["mean_length"]
    base_rank = [x for x in v["ranking"] if x in L]
    imp = [f"{n}: {(1 - m[f'{n} + SA-1000'] / m[n]) * 100:.1f}%" for n in L if f"{n} + SA-1000" in m]
    rows.append({"check": k, "ranking of provided layouts (best first)": " < ".join(base_rank),
                 "SA-1000 improvement": ", ".join(imp) if imp else "-"})
out.append("### E. Sensitivity of conclusions to the data assumptions (nearest-neighbour router, 800 test waves)\n\n"
           + pd.DataFrame(rows).to_markdown(index=False))

tim = s["timing_ms_per_wave"]
out.append("### F. Inference time per wave (ms, one CPU core unless stated)\n\n" +
           pd.Series({k: round(v, 2) for k, v in tim.items()}).to_frame("ms / wave").to_markdown())

txt = "\n\n".join(out) + "\n"
(C.RESULTS / "tables.md").write_text(txt, encoding="utf-8")
print(txt)
