"""Hyperparameter slides aligned to the OneDrive end-sem deck (RL_Project_EndSem_Presentation_Synopsis_Verbatim.pptx).

    .venv/Scripts/python scripts/hyperparam_slides_aligned.py <source deck> <output deck>

That deck presents three learned components only: the RBM demand model, the base soft-Q
router (no K = 6 fine-tune) and one base PPO slotting policy (v1; v2/v3 appear only in the
slide-29 caption), and has no batching agent. The three "Hyperparameters: ..." slides already
in the deck are refilled in place (title and slide-number placeholders kept) with tables
limited to what the deck shows. The to-do note in the "Step 3: Training the Router" title is
removed. Everything else is unchanged. Values follow src/whrl/{rbm,softq,slotting}.py,
scripts s2/s3/s4 and the run lengths in results/*.json.
"""
import sys

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

RED = RGBColor(0xA4, 0x12, 0x3F)
INK = RGBColor(0x22, 0x22, 0x22)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
ALT = RGBColor(0xF4, 0xF4, 0xF6)
FONT = "Times New Roman"
WIDTHS = [3.7, 4.8]

SLIDES = {
    "Hyperparameters: Soft-Q Router": {
        "rows": [
            ["Network", "13 features → 64, 2 Transformer layers (4 heads)"],
            ["Candidate stops per remaining item (K)", "3 nearest"],
            ["Optimiser, learning rate", "Adam, 3 × 10⁻⁴"],
            ["Temperature α (annealed)", "0.05 → 0.003"],
            ["Training iterations", "2,000 (32 episodes each)"],
            ["Gradient steps per iteration", "4"],
            ["Minibatch size", "128"],
            ["Replay buffer / warm-up", "60,000 / 2,000 transitions"],
            ["Target-network update τ", "0.01 (soft)"],
            ["Loss, gradient clip", "Huber, 1.0"],
            ["Discount γ", "1 (undiscounted)"],
            ["Reward per move", "−distance / 1000"],
        ],
        "note": "Double soft-Q target; checkpoint chosen on July waves; deployed greedy or best of 16.",
    },
    "Hyperparameters: RBM Demand Model": {
        "rows": [
            ["Model", "Bernoulli–Bernoulli RBM"],
            ["Visible units", "1 per product reference (in wave or not)"],
            ["Hidden units", "64"],
            ["Training", "Persistent contrastive divergence, k = 5"],
            ["Optimiser, learning rate", "Adam, 3 × 10⁻³"],
            ["Batch size / persistent chains", "128 / 128"],
            ["Epochs", "300"],
            ["L2 weight penalty", "1 × 10⁻⁴"],
            ["Training data", "Jan–Jul waves (Aug–Oct held out)"],
            ["Sampling: chains / burn-in / thinning", "500 / 1,000 / 20 Gibbs steps"],
            ["Synthetic waves generated", "20,000"],
        ],
        "note": "The RBM is not an RL agent; its generated waves are the PPO slotting agent's training data.",
    },
    "Hyperparameters: PPO Slotting": {
        "rows": [
            ["Products re-slotted", "30 most-demanded references"],
            ["Actions", "435 swaps + no-op, 1 swap per step"],
            ["Network", "8 → 64, 1 Transformer layer (4 heads)"],
            ["Layout decisions per episode (T)", "16"],
            ["Training episodes", "960"],
            ["Generated waves per episode", "64"],
            ["Reward router", "Nearest-neighbour"],
            ["Optimiser, learning rate", "Adam, 3 × 10⁻⁴"],
            ["Clip ε / entropy / value coef.", "0.2 / 0.01 / 0.5"],
            ["Epochs / update every / minibatch", "4 / 8 episodes / 64"],
            ["Discount γ, gradient clip", "1, 1.0"],
            ["Training layouts", "Random, Class, Dedicated (Hybrid held out)"],
        ],
        "note": "Base policy used in the results. v2/v3: up to 4 swaps per step, 8 steps; "
                "v3 uses the Soft-Q router for the reward.",
    },
}
TODO_TITLE = ("Step 3: Training the Router", "Step 3: Training the Router")


def set_cell(cell, text, size, bold, color, fill, align):
    cell.fill.solid(); cell.fill.fore_color.rgb = fill
    cell.margin_left = cell.margin_right = Inches(0.06)
    cell.margin_top = cell.margin_bottom = Inches(0.03)
    cell.vertical_anchor = 3  # middle
    p = cell.text_frame.paragraphs[0]; p.alignment = align
    r = p.add_run(); r.text = text
    f = r.font; f.name = FONT; f.size = Pt(size); f.bold = bold; f.color.rgb = color


def title_of(slide):
    for sh in slide.shapes:
        if sh.is_placeholder and sh.has_text_frame:
            t = sh.text_frame.text.strip()
            if t and not t.isdigit():
                return sh, t
    return None, ""


def refill(slide, spec):
    for sh in list(slide.shapes):
        if not sh.is_placeholder:
            sh._element.getparent().remove(sh._element)
    rows = len(spec["rows"]) + 1
    rh, top = 0.31, 2.3
    gf = slide.shapes.add_table(rows, 2, Inches(0.75), Inches(top), Inches(sum(WIDTHS)), Inches(rh * rows))
    tbl = gf._element.graphic.graphicData.tbl
    tbl.remove(tbl.tblPr); tbl.insert(0, tbl.makeelement(qn("a:tblPr"), {}))   # no theme table style
    t = gf.table
    for j, w in enumerate(WIDTHS):
        t.columns[j].width = Inches(w)
    for i in range(rows):
        t.rows[i].height = Inches(rh)
    set_cell(t.cell(0, 0), "Hyperparameter", 13, True, WHITE, RED, 1)
    set_cell(t.cell(0, 1), "Value", 13, True, WHITE, RED, 2)
    for i, row in enumerate(spec["rows"], 1):
        fill = WHITE if i % 2 else ALT
        set_cell(t.cell(i, 0), row[0], 12, True, INK, fill, 1)
        set_cell(t.cell(i, 1), row[1], 12, False, INK, fill, 2)
    tb = slide.shapes.add_textbox(Inches(0.75), Inches(top + rh * rows + 0.12), Inches(8.5), Inches(0.5))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.alignment = 2
    r = p.add_run(); r.text = spec["note"]
    f = r.font; f.name = FONT; f.size = Pt(12); f.italic = True; f.color.rgb = INK


def main(src, dst):
    prs = Presentation(src)
    done = set()
    for s in prs.slides:
        sh, t = title_of(s)
        if t in SLIDES:
            refill(s, SLIDES[t]); done.add(t)
        elif t.startswith(TODO_TITLE[0]) and t != TODO_TITLE[1]:
            runs = [r for p in sh.text_frame.paragraphs for r in p.runs]
            runs[0].text = TODO_TITLE[1]
            for r in runs[1:]:
                r.text = ""
            print("title fixed:", t, "->", TODO_TITLE[1])
    missing = set(SLIDES) - done
    assert not missing, f"slides not found: {missing}"
    prs.save(dst)
    print("saved", dst)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
