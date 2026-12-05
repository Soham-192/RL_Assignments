"""Explanation slide for the PPO slotting architecture diagram, in the end-sem deck's style.

    .venv/Scripts/python scripts/ppo_explain_slide.py

Reads the latest deck (v4) for its master/theme and writes a one-slide file
PPO_Slotting_Explanation_Slide.pptx, to paste in after "Step 5: PPO Slotting Architecture".
(The deck itself is left alone because it is open in PowerPoint.)
"""
import copy
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "RL_Project_EndSem_Presentation_Synopsis_Verbatim_v4.pptx"
DST = ROOT / "PPO_Slotting_Explanation_Slide.pptx"
REF_TITLE = "Step 5: PPO Slotting Architecture"
TITLE = "Step 5: PPO Slotting Explained"

RED = RGBColor(0xA4, 0x12, 0x3F)
INK = RGBColor(0x22, 0x22, 0x22)
PINK = RGBColor(0xF8, 0xEB, 0xEF)
FONT = "Times New Roman"

LEFT = ("Actor–critic network", [
    ("State", "30 most-demanded references × 8 features: demand, depot distance, nearest copy, "
              "centroid, slot count, distance to RBM co-picked partners"),
    ("Shared encoder", "embedding 8 → 64 + one Transformer layer (4 heads), so every reference "
                       "sees the others before it is scored"),
    ("Actor", "one MLP scores each pair from [hᵢ+hⱼ, |hᵢ−hⱼ|, 6 pair features] → 435 swaps + no-op"),
    ("Critic", "mean embedding + time left t/T → V(s), the baseline for the advantage"),
])
RIGHT = ("PPO training loop", [
    ("Action", "swap the slot footprints of references i and j (slot counts and spread kept)"),
    ("Reward", "% cut in mean route on 64 RBM waves; summed over an episode = total % gain"),
    ("Advantage", "8 episodes × 16 steps; Aₜ = Gₜ − V(sₜ), normalised"),
    ("Update", "ratio ρ clipped to [0.8, 1.2], value loss 0.5, entropy 0.01; 4 epochs, Adam"),
    ("Versions", "v2: up to 4 swaps per step (Plackett–Luce); v3: reward from the soft-Q router"),
])
TAKEAWAY = ("One shared pair scorer covers all 435 swaps, and the trained policy proposes good swaps "
            "without any route-cost evaluations.")


def para(tf, first=False):
    return tf.paragraphs[0] if first else tf.add_paragraph()


def space_after(p, pts):
    pPr = p._p.get_or_add_pPr()
    sa = pPr.makeelement(qn("a:spcAft"), {})
    sa.append(sa.makeelement(qn("a:spcPts"), {"val": str(int(pts * 100))}))
    pPr.insert(0, sa)


def bullet(p):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", "201168"); pPr.set("indent", "-201168")
    bc = pPr.makeelement(qn("a:buClr"), {})
    bc.append(bc.makeelement(qn("a:srgbClr"), {"val": "A4123F"}))
    pPr.append(bc)
    pPr.append(pPr.makeelement(qn("a:buFont"), {"typeface": "Arial"}))
    pPr.append(pPr.makeelement(qn("a:buChar"), {"char": "•"}))


def run(p, text, size, bold=False, color=INK, italic=False):
    r = p.add_run(); r.text = text
    f = r.font; f.name = FONT; f.size = Pt(size); f.bold = bold; f.italic = italic; f.color.rgb = color


def column(slide, x, y, w, h, heading, items):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True
    p = para(tf, True); space_after(p, 5); run(p, heading, 15, bold=True, color=RED)
    for lab, txt in items:
        p = para(tf); space_after(p, 5); bullet(p)
        run(p, lab + ": ", 12.5, bold=True); run(p, txt, 12.5)


def main():
    prs = Presentation(SRC)
    slides = list(prs.slides)
    ref = next(s for s in slides if any(sh.has_text_frame and sh.text_frame.text.strip() == REF_TITLE
                                        for sh in s.shapes))
    new = prs.slides.add_slide(ref.slide_layout)
    for sh in list(new.shapes):
        sh._element.getparent().remove(sh._element)
    for sh in ref.shapes:
        if sh.is_placeholder:
            new.shapes._spTree.append(copy.deepcopy(sh._element))
    for sh in new.shapes:
        if sh.has_text_frame and sh.text_frame.text.strip() == REF_TITLE:
            runs = sh.text_frame.paragraphs[0].runs
            runs[0].text = TITLE
            for r in runs[1:]:
                r.text = ""

    top = 2.3
    column(new, 0.75, top, 4.2, 3.6, *LEFT)
    box = new.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(5.12), Inches(top - 0.05),
                               Inches(4.13), Inches(3.45))
    box.adjustments[0] = 0.08
    box.fill.solid(); box.fill.fore_color.rgb = PINK
    box.line.fill.background(); box.shadow.inherit = False
    column(new, 5.22, top, 3.95, 3.5, *RIGHT)

    tb = new.shapes.add_textbox(Inches(1.0), Inches(5.9), Inches(8.0), Inches(0.6))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.alignment = 2  # centre
    run(p, "Why this design: ", 13, bold=True, color=RED); run(p, TAKEAWAY, 13, italic=True)

    # keep only the new slide
    lst = prs.slides._sldIdLst
    for sld in list(lst)[:-1]:
        prs.part.drop_rel(sld.get(qn("r:id")))
        lst.remove(sld)
    prs.save(DST)
    print("saved", DST)


if __name__ == "__main__":
    main()
