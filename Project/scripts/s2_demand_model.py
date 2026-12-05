"""Stage 4: train and validate the RBM demand model (Objective 3)."""
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from whrl import config as C
from whrl.data import build_dataset
from whrl.rbm import (WaveSampler, ref_matrix, sample_ref_sets, train_rbm, validation_metrics)

ds = build_dataset()
tr = ds.waves.waveNumber[ds.waves.split == "train"].values
te = ds.waves.waveNumber[ds.waves.split == "test"].values
refs = ds.refs
Vtr, Vte = ref_matrix(ds, tr, refs), ref_matrix(ds, te, refs)
print("visible units", len(refs), "train waves", len(Vtr), "test waves", len(Vte))

rbm = train_rbm(Vtr, nh=64, epochs=300)
torch.save(rbm.state_dict(), C.CACHE / "rbm.pt")

S = sample_ref_sets(rbm, 20000)
rng = np.random.default_rng(0)
indep = rng.random((20000, len(refs))) < Vtr.mean(0)      # baseline: independent products

res = {"rbm_vs_test": validation_metrics(Vte, S.astype(float)),
       "independent_vs_test": validation_metrics(Vte, indep.astype(float)),
       "train_vs_test": validation_metrics(Vte, Vtr)}

sampler = WaveSampler(ds, tr, refs)
synth_waves = sampler.waves_from_sets(S)
units_s = [sum(u for _, u in w) for w in synth_waves]
units_r = [sum(u for _, u in ds.wave_items[w]) for w in te]
from scipy.stats import ks_2samp
res["units_per_wave"] = {"real_mean": float(np.mean(units_r)), "synth_mean": float(np.mean(units_s)),
                         "KS": float(ks_2samp(units_r, units_s).statistic)}
items_s = [len(w) for w in synth_waves]
items_r = [len(ds.wave_items[w]) for w in te]
res["reference_sizes_per_wave"] = {"real_mean": float(np.mean(items_r)), "synth_mean": float(np.mean(items_s)),
                                   "KS": float(ks_2samp(items_r, items_s).statistic)}
json.dump(res, open(C.RESULTS / "demand_model_validation.json", "w"), indent=1)
print(json.dumps(res, indent=1))

# co-occurrence 'energy' between references for the slotting agent's state features
Cs = (S.T.astype(float) @ S.astype(float)) / len(S)
f = S.mean(0)
lift = Cs / np.maximum(np.outer(f, f), 1e-9)
pickle.dump({"refs": refs, "cooc": Cs, "freq": f, "lift": lift, "synth_waves": synth_waves},
            open(C.CACHE / "demand.pkl", "wb"))

fig, ax = plt.subplots(1, 3, figsize=(14, 4))
bins = np.arange(0, 22)
ax[0].hist(Vte.sum(1), bins, alpha=.6, density=True, label="real (test)")
ax[0].hist(S.sum(1), bins, alpha=.6, density=True, label="RBM")
ax[0].set_xlabel("distinct references per wave"); ax[0].legend()
ax[1].scatter(Vte.mean(0), S.mean(0), s=8); ax[1].plot([0, .4], [0, .4], "k--", lw=.8)
ax[1].set_xlabel("real frequency"); ax[1].set_ylabel("RBM frequency")
iu = np.triu_indices(len(refs), 1)
Cr = (Vte.T @ Vte) / len(Vte)
Ci = (indep.T.astype(float) @ indep.astype(float)) / len(indep)
ax[2].scatter(Cr[iu], Cs[iu], s=3, alpha=.5, label="RBM")
ax[2].scatter(Cr[iu], Ci[iu], s=3, alpha=.3, label="independent")
ax[2].set_xlabel("real pair co-occurrence"); ax[2].set_ylabel("model"); ax[2].legend()
plt.tight_layout(); plt.savefig(C.FIGS / "demand_model_validation.png", dpi=130)
