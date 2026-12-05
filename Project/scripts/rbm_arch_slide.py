"""RBM (demand model) architecture diagram sized for a 4:3 slide, and a deck copy with the slide added.

    .venv/Scripts/python scripts/rbm_arch_slide.py            # figure + deck
    .venv/Scripts/python scripts/rbm_arch_slide.py --no-deck  # figure only

Writes results/figures/rbm_architecture_slide.png and
RL_Project_EndSem_Presentation_Synopsis_Verbatim_v4.pptx (v3 + a new slide after "Step 4: Demand Model (RBM)").
Numbers follow src/whrl/rbm.py (RBM, train_rbm, sample_ref_sets, WaveSampler), scripts/s2_demand_model.py,
results/rbm_training.log and results/demand_model_validation.json.
"""
import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "report"))
import make_diagrams as md  # noqa: E402,F401  (shared palette and drawing helpers)
from make_diagrams import ROLE, INK, MUTED, block, conn, group  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch  # noqa: E402

FIG = ROOT / "results" / "figures" / "rbm_architecture_slide.png"
SRC = ROOT / "RL_Project_EndSem_Presentation_Synopsis_Verbatim_v3.pptx"
DST = ROOT / "RL_Project_EndSem_Presentation_Synopsis_Verbatim_v4.pptx"
AFTER = "Step 4: Demand Model (RBM)"
TITLE = "Step 4: RBM Architecture"

W, H = 8.6, 4.55
R = 0.15  # neuron radius


def units(ax, xs, y, labels, role):
    """Row of neurons; a None label draws an ellipsis instead of a circle."""
    ec, fc = ROLE[role]
    pts = []
    for x, lab in zip(xs, labels):
        if lab is None:
            ax.text(x, y, "···", ha="center", va="center", fontsize=12, color=MUTED, weight="bold", zorder=3)
            continue
        ax.add_patch(Circle((x, y), R, fc=fc, ec=ec, lw=1.1, zorder=3))
        ax.text(x, y, lab, ha="center", va="center", fontsize=7.6, color=INK, zorder=4)
        pts.append(x)
    return pts


def linspace(a, b, n):
    return [a + (b - a) * i / (n - 1) for i in range(n)]


def draw():
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

    # ---------------------------------------------------------------- bipartite graph
    group(ax, 0.05, 1.72, 5.45, 2.7, "RESTRICTED BOLTZMANN MACHINE  (Bernoulli–Bernoulli, 190 × 64)")
    ax.texts[-1].set_fontsize(8.4)

    yh, yv = 3.72, 2.3
    hx = linspace(2.2, 4.6, 7)
    vx = linspace(1.85, 4.95, 9)
    hl = ["h₁", "h₂", "h₃", None, "h₆₂", "h₆₃", "h₆₄"]
    vl = ["v₁", "v₂", "v₃", "v₄", None, "v₁₈₇", "v₁₈₈", "v₁₈₉", "v₁₉₀"]
    hxs = [x for x, l in zip(hx, hl) if l]
    vxs = [x for x, l in zip(vx, vl) if l]
    for a in vxs:                      # every visible unit linked to every hidden unit, none within a layer
        for b in hxs:
            ax.plot([a, b], [yv + R, yh - R], color="#9AA3AF", lw=0.45, zorder=1.6)
    units(ax, hx, yh, hl, "ebm")
    units(ax, vx, yv, vl, "data")

    ax.text(0.2, yh + 0.1, "Hidden  h ∈ {0,1}⁶⁴", ha="left", va="center", fontsize=9.2, weight="bold", color=INK)
    ax.text(0.2, yh - 0.14, "latent ‘bought-together’\nfactors, bias b", ha="left", va="center",
            fontsize=7.6, color=MUTED, linespacing=1.2)
    ax.text(0.2, yv + 0.1, "Visible  v ∈ {0,1}¹⁹⁰", ha="left", va="center", fontsize=9.2, weight="bold", color=INK)
    ax.text(0.2, yv - 0.14, "vᵢ = 1 if reference i\nis in the wave, bias a", ha="left", va="center",
            fontsize=7.6, color=MUTED, linespacing=1.2)
    ax.text(3.4, (yh + yv) / 2, "  W ∈ ℝ¹⁹⁰ˣ⁶⁴  ", ha="center", va="center", fontsize=8.6, weight="bold",
            color=ROLE["ebm"][0], zorder=5, bbox=dict(fc="white", ec=ROLE["ebm"][0], lw=0.8,
                                                      boxstyle="round,pad=0.25"))

    # up / down conditionals on the right edge of the graph
    xa = 5.22
    conn(ax, [(xa, yv + 0.05), (xa, yh - 0.05)], lw=1.1)
    conn(ax, [(xa + 0.12, yh - 0.05), (xa + 0.12, yv + 0.05)], lw=1.1)
    ax.text(xa - 0.06, (yh + yv) / 2 + 0.16, "p(h|v)  ↑", ha="right", va="center", fontsize=7.6, color=MUTED, style="italic", zorder=5, bbox=dict(fc="white", ec="none", pad=0.5))
    ax.text(xa - 0.06, (yh + yv) / 2 - 0.16, "p(v|h)  ↓", ha="right", va="center", fontsize=7.6, color=MUTED, style="italic", zorder=5, bbox=dict(fc="white", ec="none", pad=0.5))
    ax.text(2.85, 1.9, "no visible–visible or hidden–hidden links  →  each layer is sampled in one block",
            ha="center", va="center", fontsize=7.6, color=MUTED, style="italic", zorder=5, bbox=dict(fc="white", ec="none", pad=0.5))

    # ---------------------------------------------------------------- equations panel
    ec, fc = ROLE["ebm"]
    px, py, pw, ph = 5.72, 1.72, 2.83, 2.7
    block(ax, px, py, pw, ph, "Energy model",
          "E(v, h) = −aᵀv − bᵀh − vᵀWh\n"
          "p(v, h) ∝ exp(−E(v, h))\n\n"
          "Free energy (h summed out)\n"
          "F(v) = −aᵀv − Σⱼ softplus(bⱼ + vᵀW:ⱼ)\n\n"
          "Conditionals (factorised)\n"
          "p(hⱼ=1 | v) = σ(bⱼ + vᵀW:ⱼ)\n"
          "p(vᵢ=1 | h) = σ(aᵢ + Wᵢ: h)",
          "ebm", fs=9.6, bfs=8.8, hh=0.3)

    # ---------------------------------------------------------------- training + generation pipeline
    by, bh, bw = 0.22, 1.22, 1.55
    xs = [0.05, 1.78, 3.51, 5.24, 6.97]
    block(ax, xs[0], by, bw, bh, "Training waves",
          "7,159 waves\n→ binary v (190)\nheld out: 2,548", "data", fs=9.0, bfs=7.8, hh=0.3)
    block(ax, xs[1], by, bw, bh, "PCD-5 update",
          "F(v_data) − F(v_chain)\n+ 10⁻⁴‖W‖²\nAdam 3e-3, batch 128\n300 epochs",
          "loss", fs=9.0, bfs=7.8, hh=0.3)
    block(ax, xs[2], by, bw, bh, "Block Gibbs sampling",
          "500 chains\nburn-in 1,000, thin 20\n→ 20,000 reference sets",
          "ebm", fs=9.0, bfs=7.8, hh=0.3)
    block(ax, xs[3], by, bw, bh, "WaveSampler",
          "each reference draws a\nhistorical (size, units)\nblock; trim / fill to\nsampled cart size",
          "agent", fs=9.0, bfs=7.8, hh=0.3)
    block(ax, xs[4], by, bw + 0.03, bh, "Synthetic waves",
          "PPO slotting reward\n(64 eval waves)\n+ co-pick features\nfor the slotting state",
          "env", fs=9.0, bfs=7.8, hh=0.3)
    for i in range(4):
        if i == 1:
            continue
        conn(ax, [(xs[i] + bw, by + bh / 2), (xs[i + 1], by + bh / 2)], lw=1.1)
    # training updates the RBM, the trained RBM feeds the sampler
    conn(ax, [(xs[1] + bw / 2, by + bh), (xs[1] + bw / 2, 1.72)], "update W, a, b", (xs[1] + bw / 2, 1.555),
         lw=1.1, lfs=8.0)
    conn(ax, [(xs[2] + bw / 2, 1.72), (xs[2] + bw / 2, by + bh)], "trained RBM", (xs[2] + bw / 2, 1.555),
         lw=1.1, lfs=8.0)

    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("saved", FIG)


def build_deck():
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.util import Inches, Pt
    from PIL import Image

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
            r[0].text = TITLE
            for extra in r[1:]:
                extra.text = ""

    # same placement as the PPO architecture slide: 7.7 in wide picture, one-line caption below
    iw, ih = Image.open(FIG).size
    wid = 7.7
    hgt = wid * ih / iw
    new.shapes.add_picture(str(FIG), Inches(1.15), Inches(2.12), Inches(wid), Inches(hgt))

    tb = new.shapes.add_textbox(Inches(1.1), Inches(2.12 + hgt + 0.06), Inches(7.8), Inches(0.35))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = ("64 hidden units capture which products are ordered together; synthetic waves match held-out "
              "co-occurrence (cov. r = 0.87 vs −0.01 for independent products).")
    r.font.name = "Times New Roman"; r.font.size = Pt(12); r.font.bold = True
    r.font.color.rgb = RGBColor(34, 34, 34)

    lst = prs.slides._sldIdLst                       # move the new slide right after the reference slide
    el = lst[-1]
    lst.remove(el)
    lst.insert(idx + 1, el)
    prs.save(DST)
    print("saved", DST, "new slide number", idx + 2)


if __name__ == "__main__":
    draw()
    if "--no-deck" not in sys.argv:
        build_deck()
