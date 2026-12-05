"""PPO (slotting agent) architecture diagram sized for a 4:3 slide, and a deck copy with the slide added.

    .venv/Scripts/python scripts/ppo_arch_slide.py

Writes results/figures/ppo_architecture_slide.png and
RL_Project_EndSem_Presentation_Synopsis_Verbatim_v3.pptx (v2 + a new slide after "Step 5: Slotting Training").
Numbers follow src/whrl/slotting.py (SlotPolicy, train_ppo) and the deck's slide 28.
"""
import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "report"))
import make_diagrams as md  # noqa: E402  (shared palette and drawing helpers)
from make_diagrams import ROLE, INK, MUTED, block, conn, group  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

FIG = ROOT / "results" / "figures" / "ppo_architecture_slide.png"
SRC = ROOT / "RL_Project_EndSem_Presentation_Synopsis_Verbatim_v2.pptx"
DST = ROOT / "RL_Project_EndSem_Presentation_Synopsis_Verbatim_v3.pptx"
AFTER = "Step 5: Slotting Training"

W, H = 8.6, 4.55


def layer(ax, x, y, w, h, title, sub=None, role="agent"):
    ec, fc = ROLE[role]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                fc=fc, ec=ec, lw=1.1, zorder=2))
    ax.text(x + w / 2, y + h / 2 + (0.12 if sub else 0), title, ha="center", va="center", fontsize=9.6,
            weight="bold", color=INK, zorder=3, linespacing=1.15)
    if sub:
        ax.text(x + w / 2, y + h / 2 - 0.19, sub, ha="center", va="center", fontsize=8.4, color=MUTED, zorder=3)


def draw():
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

    # ---------------------------------------------------------------- actor-critic network
    group(ax, 0.05, 1.78, 8.5, 2.62, "ACTOR–CRITIC NETWORK  (shared encoder)")
    ax.texts[-1].set_fontsize(8.4)
    y, h = 2.62, 0.82
    layer(ax, 0.2, y, 1.3, h, "Reference\nfeatures", "30 refs × 8", "data")
    layer(ax, 1.75, y, 1.3, h, "Embedding", "Linear–ReLU–Linear\n8 → 64")
    ax.texts[-1].set_y(y + h / 2 - 0.22); ax.texts[-2].set_y(y + h / 2 + 0.2)
    layer(ax, 3.3, y, 1.45, h, "Transformer\nencoder × 1", "d = 64, 4 heads → hᵢ")
    layer(ax, 5.0, y, 1.6, h, "Actor: pair head", "MLP[hᵢ+hⱼ, |hᵢ−hⱼ|, pᵢⱼ]")
    layer(ax, 6.85, y, 1.55, h, "Policy π(a|s)", "435 swap logits\n+ 1 no-op logit")
    ax.texts[-1].set_y(y + h / 2 - 0.22); ax.texts[-2].set_y(y + h / 2 + 0.2)
    layer(ax, 5.0, 3.68, 1.6, 0.5, "Pair features  435 × 6", None, "data")
    layer(ax, 3.3, 1.92, 1.45, 0.5, "Critic: value head", None, "agent")
    ax.text(4.95, 2.17, "MLP[mean h ; t/T] → V(s)", ha="left", va="center", fontsize=8.4, color=MUTED)
    for a, b in [(1.5, 1.75), (3.05, 3.3), (4.75, 5.0), (6.6, 6.85)]:
        conn(ax, [(a, y + h / 2), (b, y + h / 2)], lw=1.1)
    conn(ax, [(5.8, 3.68), (5.8, y + h)], lw=1.1)
    conn(ax, [(4.025, y), (4.025, 2.42)], lw=1.1)
    ax.text(0.98, 2.2, "per reference: demand, mean / nearest\ndepot distance, centroid, slot count,\n"
            "distance to RBM co-picked partners", fontsize=7.3, color=MUTED, style="italic", va="center",
            linespacing=1.25)

    # ---------------------------------------------------------------- PPO loop
    by, bh = 0.32, 1.18
    block(ax, 0.2, by, 2.3, bh, "Slotting environment",
          "state: slot assignment σₜ\nswap = exchange slot footprints\nrₜ = % cut in mean route (64 RBM waves)",
          "env", fs=9.6, bfs=8.0, hh=0.3)
    block(ax, 2.8, by, 2.55, bh, "Rollout buffer",
          "8 episodes × 16 steps\nreturns Gₜ, advantages Aₜ = Gₜ − V(sₜ)\n(normalised)",
          "data", fs=9.6, bfs=8.0, hh=0.3)
    block(ax, 5.65, by, 2.75, bh, "PPO update  (Adam 3e-4)",
          "min(ρA, clip(ρ, 0.8, 1.2)·A)\n+ 0.5 (V − G)² − 0.01 H(π)\n4 epochs, minibatch 64\n→ updates actor + critic θ",
          "loss", fs=9.6, bfs=8.0, hh=0.3)
    conn(ax, [(2.5, by + bh / 2), (2.8, by + bh / 2)], lw=1.1)
    conn(ax, [(5.35, by + bh / 2), (5.65, by + bh / 2)], lw=1.1)
    # state up into the network
    conn(ax, [(0.85, by + bh), (0.85, y)], "state", (0.85, 1.78), lw=1.1, lfs=8.2)
    # action: out of the policy's right side, down the margin, back along the bottom to the env
    conn(ax, [(8.4, y + h / 2), (8.47, y + h / 2), (8.47, 0.13), (1.35, 0.13), (1.35, by)],
         "action: swap(i, j) or no-op", (4.3, 0.13), lw=1.1, lfs=8.2)
    # V(s) to buffer
    conn(ax, [(4.025, 1.92), (4.025, by + bh)], "V(s)", (4.025, 1.78), lw=1.1, lfs=8.2)

    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("saved", FIG)


def build_deck():
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.util import Inches, Pt
    from pptx.enum.text import PP_ALIGN

    prs = Presentation(SRC)
    slides = list(prs.slides)
    idx = next(i for i, s in enumerate(slides) if any(
        sh.has_text_frame and sh.text_frame.text.strip() == AFTER for sh in s.shapes))
    ref = slides[idx]
    new = prs.slides.add_slide(ref.slide_layout)
    for sh in list(new.shapes):                      # start empty, copy the reference's number + title
        sh._element.getparent().remove(sh._element)
    for sh in ref.shapes:
        if sh.is_placeholder:
            new.shapes._spTree.append(copy.deepcopy(sh._element))
    for sh in new.shapes:
        if sh.has_text_frame and sh.text_frame.text.strip() == AFTER:
            r = sh.text_frame.paragraphs[0].runs
            r[0].text = "Step 5: PPO Slotting Architecture"
            for extra in r[1:]:
                extra.text = ""

    # picture + one caption line, kept inside the deck's rounded content frame
    from PIL import Image
    iw, ih = Image.open(FIG).size
    wid = 7.7
    hgt = wid * ih / iw
    new.shapes.add_picture(str(FIG), Inches((10 - wid) / 2), Inches(2.12), Inches(wid), Inches(hgt))

    tb = new.shapes.add_textbox(Inches(1.1), Inches(2.12 + hgt + 0.02), Inches(7.8), Inches(0.35))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = ("Shared encoder: actor scores 435 swaps + no-op, critic V(s) is the PPO baseline. "
              "v2/v3: ≤ 4 swaps per step.")
    r.font.name = "Times New Roman"; r.font.size = Pt(12); r.font.bold = True
    r.font.color.rgb = RGBColor(34, 34, 34)

    # move the new slide right after the reference slide
    lst = prs.slides._sldIdLst
    el = lst[-1]
    lst.remove(el)
    lst.insert(idx + 1, el)
    prs.save(DST)
    print("saved", DST, "new slide number", idx + 2)


if __name__ == "__main__":
    draw()
    if "--no-deck" not in sys.argv:
        build_deck()
