"""Figures for the logged PPO run. Every plotted value comes from the CSVs written by the run."""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "font.size": 10, "axes.titlesize": 11,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})


def _save(fig, out_dir, stem):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")


def plot_validation(val, out_dir, stem="fig1_fixed_validation_route_distance"):
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    base = float(val.baseline_mean_LU.iloc[0])
    ax.axhline(base, color=INK2, ls="--", lw=1.4, label=f"Unchanged layout (no swaps): {base:.1f} LU")
    ax.plot(val.episode, val.val_mean_LU, color=BLUE, lw=2, marker="o", ms=5,
            label="PPO greedy policy, 16 decisions")
    b = val[val.is_best].iloc[0]
    ax.plot([b.episode], [b.val_mean_LU], marker="*", ms=16, color=ORANGE, mec="white", mew=1, zorder=5,
            label=f"Lowest validation distance: episode {int(b.episode)} ({b.val_mean_LU:.1f} LU)")
    ax.set_xlabel("Training episode (checkpoint)")
    ax.set_ylabel("Mean validation route distance (LU)")
    ax.set_title("Fixed-validation route distance during base-PPO training\n"
                 "SYNTHETIC validation: 96 RBM-generated waves held out of training; "
                 "Random, Class, Dedicated layouts; NN router", fontsize=9.5)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    _save(fig, out_dir, stem)
    return fig


def plot_validation_per_layout(val, out_dir, layouts=("Random", "Class", "Dedicated"),
                               stem="figS1_fixed_validation_per_layout"):
    fig, axes = plt.subplots(1, len(layouts), figsize=(11, 3.4))
    for ax, n in zip(axes, layouts):
        ax.axhline(val[f"baseline_{n}_LU"].iloc[0], color=INK2, ls="--", lw=1.2, label="Unchanged layout")
        ax.plot(val.episode, val[f"val_{n}_LU"], color=BLUE, lw=2, marker="o", ms=4, label="PPO greedy")
        ax.set_title(n)
        ax.set_xlabel("Training episode")
    axes[0].set_ylabel("Validation route distance (LU)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Per-layout fixed-validation distance (synthetic RBM validation waves, NN router)", fontsize=10)
    fig.tight_layout()
    _save(fig, out_dir, stem)
    return fig


def plot_training_reduction(ep, out_dir, ma=20, stem="fig2_training_route_reduction"):
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.axhline(0, color=INK2, lw=1)
    ax.plot(ep.episode, ep.reduction_LU, color=BLUE, lw=0.8, alpha=0.45, marker="o", ms=2.2,
            label="Per-episode reduction (initial − final mean LU)")
    ax.plot(ep.episode, ep[f"reduction_LU_MA{ma}"], color=ORANGE, lw=2.2,
            label=f"Trailing {ma}-episode moving average")
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Route reduction on the episode's own waves (LU)")
    ax.set_title("Training route reduction per episode (base PPO, sampled actions)\n"
                 "Each episode has a different layout, random start perturbation and 64 RBM waves",
                 fontsize=9.5)
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    _save(fig, out_dir, stem)
    return fig


def plot_losses(upd, out_dir, stem="fig3_ppo_update_losses"):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
    for ax, col, lab, c in zip(axes, ["policy_loss", "value_loss", "entropy"],
                               ["Policy (clipped surrogate) loss", "Value loss (MSE, before ×0.5)",
                                "Entropy of first pick"], [BLUE, ORANGE, AQUA]):
        ax.plot(upd.after_episode, upd[col], color=c, lw=1.4, marker="o", ms=2)
        ax.set_title(lab, fontsize=9.5)
        ax.set_xlabel("Episode at update")
    fig.suptitle("PPO update statistics (mean over all minibatches of each update; one update per 8 episodes)",
                 fontsize=10)
    fig.tight_layout()
    _save(fig, out_dir, stem)
    return fig


# ---------------------------------------------------------------- Soft-Q measurement of the same run
def plot_softq_training(ep, out_dir, ma=20, stem="fig4_softq_training_route_reduction"):
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.axhline(0, color=INK2, lw=1)
    ax.plot(ep.episode, ep.softq_reduction_LU, color=BLUE, lw=0.8, alpha=0.45, marker="o", ms=2.2,
            label="Per-episode reduction, Soft-Q router (initial − final mean LU)")
    ax.plot(ep.episode, ep[f"softq_reduction_LU_MA{ma}"], color=ORANGE, lw=2.2,
            label=f"Trailing {ma}-episode moving average")
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Soft-Q route reduction on the episode's waves (LU)")
    ax.set_title("TRAINING: base PPO episodes measured with the Soft-Q router\n"
                 "Reward used for learning = nearest-neighbour; each episode has its own layout, "
                 "start perturbation and 64 RBM waves", fontsize=9.5)
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    _save(fig, out_dir, stem)
    return fig


def plot_softq_validation(val, best_ep, out_dir, stem="fig5_softq_fixed_validation"):
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    base = float(val.unchanged_mean_softq_LU.iloc[0])
    ax.axhline(base, color=INK2, ls="--", lw=1.4, label=f"Unchanged layout (no swaps): {base:.1f} LU")
    ax.plot(val.episode, val.mean_softq_LU, color=BLUE, lw=2, marker="o", ms=5,
            label="PPO greedy policy, 16 decisions")
    b = val[val.episode == best_ep].iloc[0]
    ax.plot([b.episode], [b.mean_softq_LU], marker="*", ms=16, color=ORANGE, mec="white", mew=1, zorder=5,
            label=f"Selected checkpoint: episode {int(b.episode)} ({b.mean_softq_LU:.1f} LU)")
    ax.set_xlabel("Training episode (checkpoint)")
    ax.set_ylabel("Mean Soft-Q route distance (LU)")
    ax.set_title("VALIDATION (used for checkpoint selection), Soft-Q router\n"
                 "SYNTHETIC: 96 RBM-generated waves held out of training; Random, Class, Dedicated layouts",
                 fontsize=9.5)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    _save(fig, out_dir, stem)
    return fig


def plot_softq_test(test_tr, test_hy, best_ep, n_waves, out_dir, stem="fig6_softq_test_route_distance"):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for ax, d, col, base_col, title in [
            (axes[0], test_tr, "mean_softq_LU", "unchanged_mean_softq_LU", "Training layouts (mean of Random, Class, Dedicated)"),
            (axes[1], test_hy, "Hybrid_softq_LU", "Hybrid_unchanged_softq_LU", "Held-out layout: Hybrid")]:
        base = float(d[base_col].iloc[0])
        ax.axhline(base, color=INK2, ls="--", lw=1.4, label=f"Unchanged layout: {base:.1f} LU")
        ax.plot(d.episode, d[col], color=BLUE, lw=2, marker="o", ms=4.5, label="PPO greedy policy, 16 decisions")
        b = d[d.episode == best_ep].iloc[0]
        ax.plot([b.episode], [b[col]], marker="*", ms=15, color=ORANGE, mec="white", mew=1, zorder=5,
                label=f"Checkpoint chosen on validation (ep {best_ep}): {b[col]:.1f} LU")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Training episode (checkpoint)")
        ax.legend(loc="lower left", fontsize=8)
    axes[0].set_ylabel("Mean Soft-Q route distance (LU)")
    fig.suptitle(f"TESTING: real August–October waves ({n_waves:,}), Soft-Q router — not used for checkpoint selection",
                 fontsize=10.5)
    fig.tight_layout()
    _save(fig, out_dir, stem)
    return fig
