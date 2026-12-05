"""Hyperparameter slides (one per learned component), in the end-sem deck's style.

    .venv/Scripts/python scripts/hyperparam_slides.py

Reads the latest deck (v5) for its master/theme and writes Hyperparameter_Slides.pptx
(4 slides) to paste in before "Results: Demand Model". The deck itself is left alone.
Values follow src/whrl/{rbm,softq,slotting,batching}.py, the scripts s2/s3/s4/s8/s9/s10,
and the run lengths logged in results/*.json.
"""
import copy
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "RL_Project_EndSem_Presentation_Synopsis_Verbatim_v5.pptx"
DST = ROOT / "Hyperparameter_Slides.pptx"
REF_TITLE = "Step 5: PPO Slotting Architecture"

RED = RGBColor(0xA4, 0x12, 0x3F)
INK = RGBColor(0x22, 0x22, 0x22)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
ALT = RGBColor(0xF4, 0xF4, 0xF6)
FONT = "Times New Roman"

SLIDES = [
    {
        "title": "Hyperparameters: RBM Demand Model",
        "cols": ["Hyperparameter", "Value"], "widths": [3.6, 4.9],
        "rows": [
            ["Model", "Bernoulli–Bernoulli RBM"],
            ["Visible units", "1 per product reference (in wave or not)"],
            ["Hidden units", "64"],
            ["Training", "Persistent contrastive divergence, k = 5"],
            ["Optimiser, learning rate", "Adam, 3 × 10⁻³"],
            ["Batch size / persistent chains", "128 / 128"],
            ["Epochs", "300"],
            ["L2 weight penalty", "1 × 10⁻⁴"],
            ["Weight initialisation", "N(0, 0.01²); visible bias = logit of frequency"],
            ["Training data", "Jan–Jul waves (Aug–Oct for validation)"],
            ["Sampling: chains / burn-in / thinning", "500 / 1,000 / 20 Gibbs steps"],
            ["Synthetic waves generated", "20,000"],
        ],
        "note": "The RBM is not trained with RL; its samples are the training waves for the slotting PPO agent.",
    },
    {
        "title": "Hyperparameters: Soft-Q Router",
        "cols": ["Hyperparameter", "Base agent", "K = 6 fine-tune"], "widths": [3.3, 2.7, 2.5],
        "rows": [
            ["Network", "2 Transformer layers, d = 64", "same, warm-started"],
            ["Candidate stops per item (K)", "3", "6"],
            ["Learning rate (Adam)", "3 × 10⁻⁴", "1 × 10⁻⁴"],
            ["Temperature α (annealed)", "0.05 → 0.003", "0.01 → 0.003"],
            ["Training iterations", "2,000", "600"],
            ["Episodes / updates per iteration", "32 / 4", "32 / 4"],
            ["Minibatch size", "128", "128"],
            ["Replay buffer / warm-up", "60,000 / 2,000", "same"],
            ["Target-network update τ", "0.01 (soft)", "0.01"],
            ["Loss, gradient clip", "Huber, 1.0", "Huber, 1.0"],
            ["Discount γ", "1 (undiscounted)", "1"],
            ["Reward", "−distance / 1000", "same"],
        ],
        "note": "Double soft-Q target; model selection on July waves; inference greedy or best-of-16.",
    },
    {
        "title": "Hyperparameters: PPO Slotting",
        "cols": ["Hyperparameter", "v1", "v2", "v3"], "widths": [3.1, 1.9, 1.75, 1.75],
        "rows": [
            ["Swaps per action", "1", "up to 4", "up to 4"],
            ["Steps per episode (T)", "16", "8", "8"],
            ["Episodes", "960", "+2,000", "+300"],
            ["Warm start", "—", "from v1", "from v2"],
            ["Learning rate (Adam)", "3 × 10⁻⁴", "2 × 10⁻⁴", "1 × 10⁻⁴"],
            ["RBM waves per episode", "64", "64", "48"],
            ["Reward router", "Nearest-nbr", "Nearest-nbr", "Soft-Q agent"],
            ["Clip ε / entropy / value coef.", "0.2 / 0.01 / 0.5", "same", "same"],
            ["Epochs / update every / minibatch", "4 / 8 eps / 64", "same", "same"],
            ["Discount γ, gradient clip", "1, 1.0", "same", "same"],
        ],
        "note": "Top 30 references (435 swap pairs + no-op); 1 Transformer layer, d = 64; trained on "
                "Random, Class, Dedicated; Hybrid held out.",
    },
    {
        "title": "Hyperparameters: PPO Batching",
        "cols": ["Hyperparameter", "Value"], "widths": [3.6, 4.9],
        "rows": [
            ["Network", "MLP 10→64 + 2 Transformer layers (4 heads)"],
            ["Heads", "order scores, close-cart, value V(s)"],
            ["Cart capacity Q", "24 units"],
            ["Episode", "window of 48 consecutive orders"],
            ["Episodes", "3,000"],
            ["Learning rate (Adam)", "3 × 10⁻⁴"],
            ["Clip ε / entropy / value coef.", "0.2 / 0.01 / 0.5"],
            ["Epochs / update every / minibatch", "4 / 8 episodes / 128"],
            ["Discount γ, gradient clip", "1, 1.0"],
            ["Reward", "−(cart route length) / 1000 on closing"],
            ["Training data", "Jan–Jul days × 4 layouts"],
        ],
        "note": "Advantage = Monte-Carlo return − V(s), normalised; inference greedy or best-of-8.",
    },
]


def set_cell(cell, text, size, bold, color, fill, align):
    cell.fill.solid(); cell.fill.fore_color.rgb = fill
    cell.margin_left = cell.margin_right = Inches(0.06)
    cell.margin_top = cell.margin_bottom = Inches(0.03)
    cell.vertical_anchor = 3  # middle
    tf = cell.text_frame
    p = tf.paragraphs[0]; p.alignment = align
    r = p.add_run(); r.text = text
    f = r.font; f.name = FONT; f.size = Pt(size); f.bold = bold; f.color.rgb = color


def add_slide(prs, ref, spec):
    new = prs.slides.add_slide(ref.slide_layout)
    for sh in list(new.shapes):
        sh._element.getparent().remove(sh._element)
    for sh in ref.shapes:
        if sh.is_placeholder:
            new.shapes._spTree.append(copy.deepcopy(sh._element))
    for sh in new.shapes:
        if sh.has_text_frame and sh.text_frame.text.strip() == REF_TITLE:
            runs = sh.text_frame.paragraphs[0].runs
            runs[0].text = spec["title"]
            for r in runs[1:]:
                r.text = ""

    rows, cols = len(spec["rows"]) + 1, len(spec["cols"])
    rh = 0.34 if rows <= 12 else 0.3
    top = 2.35
    gf = new.shapes.add_table(rows, cols, Inches(0.75), Inches(top), Inches(sum(spec["widths"])),
                              Inches(rh * rows))
    tbl = gf._element.graphic.graphicData.tbl
    tbl.remove(tbl.tblPr); tbl.insert(0, tbl.makeelement(qn("a:tblPr"), {}))   # no theme table style
    t = gf.table
    for j, w in enumerate(spec["widths"]):
        t.columns[j].width = Inches(w)
    for i in range(rows):
        t.rows[i].height = Inches(rh)
    for j, h in enumerate(spec["cols"]):
        set_cell(t.cell(0, j), h, 13, True, WHITE, RED, 1 if j == 0 else 2)
    for i, row in enumerate(spec["rows"], 1):
        fill = WHITE if i % 2 else ALT
        for j, v in enumerate(row):
            set_cell(t.cell(i, j), v, 12, j == 0, INK, fill, 1 if j == 0 else 2)

    tb = new.shapes.add_textbox(Inches(0.75), Inches(top + rh * rows + 0.12), Inches(8.5), Inches(0.5))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.alignment = 2
    r = p.add_run(); r.text = spec["note"]
    f = r.font; f.name = FONT; f.size = Pt(12); f.italic = True; f.color.rgb = INK


def main():
    prs = Presentation(SRC)
    slides = list(prs.slides)
    n_old = len(slides)
    ref = next(s for s in slides if any(sh.has_text_frame and sh.text_frame.text.strip() == REF_TITLE
                                        for sh in s.shapes))
    for spec in SLIDES:
        add_slide(prs, ref, spec)
    lst = prs.slides._sldIdLst
    for sld in list(lst)[:n_old]:
        prs.part.drop_rel(sld.get(qn("r:id")))
        lst.remove(sld)
    prs.save(DST)
    print("saved", DST)


if __name__ == "__main__":
    main()
