"""Single-panel RBM reconstruction-loss figure from results/rbm_training.json (run s2b first)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from whrl import config as C

H = json.load(open(C.RESULTS / "rbm_training.json"))
ep = H["epoch"]
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(ep, H["train"]["recon_bce"], label="train (Jan–Jul)")
ax.plot(ep, H["val"]["recon_bce"], label="held-out (Aug–Oct)")
ax.set_xlabel("epoch")
ax.set_ylabel("reconstruction cross-entropy per wave")
ax.set_title("RBM reconstruction loss")
ax.grid(alpha=.3); ax.legend()
plt.tight_layout()
out = C.FIGS / "rbm_reconstruction_loss.png"
plt.savefig(out, dpi=200)
print("saved", out)
