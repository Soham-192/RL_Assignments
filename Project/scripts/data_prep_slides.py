"""Replace the vague "Step 1: Data Preparation" slide with two detailed slides, then renumber.

    .venv/Scripts/python scripts/data_prep_slides.py <deck in> <deck out>

Slide A "Step 1: Which File Feeds What": each CSV, the columns used, what it becomes, who uses it.
Slide B "Step 1: How the Files Are Joined": the join pipeline with keys and resulting counts.
Every slide's typed slide-number placeholder is then set to its real position.

Counts come from src/whrl/data.py on the raw CSVs (results/data_stats.json plus a recount):
Picking_Wave 215,192 rows (1 unit each), 9,707 waves; Customer_Order 122,370 lines, 32,634 orders,
77 order-only waves; 7,170 (reference, size) items in waves + layouts; 2,907 common items = 83.5 %
of units; 642 waves empty after the coverage rule; non-empty waves: train 6,627, test 2,438;
RBM visible units = 190 references seen in training waves.
"""
import copy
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
OLD_TITLE = "Step 1: Data Preparation"

FILES = {
    "title": "Step 1: Which File Feeds What",
    "cols": ["CSV file", "Columns used", "Becomes in the model", "Used by"],
    "widths": [2.35, 2.05, 2.6, 1.5],
    "first_bold": True,
    "rh": 0.55,
    "rows": [
        ["Picking_Wave.csv\n215,192 rows, 1 unit each", "waveNumber, reference, Size (US), quantityToPick",
         "Wave contents: list of (item, units) for every wave", "RBM, router, slotting"],
        ["Customer_Order.csv\n122,370 order lines", "waveNumber, creationDate",
         "Date of each wave → month → train / test split", "Data split"],
        ["Storage_Location.csv\n2,292 locations", "originalLocation, x, y\n(z = rack level, not used)",
         "Location → pick stop on its aisle (466 stops)", "Simulator"],
        ["Support_Points_Navigation.csv\n44 points", "(x, y) and label, parsed from one unbroken line",
         "17 picking aisles, 3 cross aisles, depot CC‑01", "Simulator"],
        ["Random / Class / Dedicated / Hybrid_Storage.csv", "Location + 18 slot cells \"reference;size\"",
         "Slot table → the stops that hold each item", "Router, slotting"],
        ["Product.csv", "—", "Not used (ABC class is already in the Class layout)", "—"],
    ],
    "note": "Item key = (reference, Size (US)): the key that links the waves to the layouts "
            "(7,170 distinct items in waves and layouts).",
}

JOINS = {
    "title": "Step 1: How the Files Are Joined",
    "cols": ["#", "Operation", "Join key", "Result"],
    "widths": [0.4, 3.05, 2.0, 3.05],
    "first_bold": False,
    "rh": 0.45,
    "rows": [
        ["1", "Clean: strip padded codes and headers; Random uses ',' and the others ';' + a class column",
         "—", "Six consistent tables"],
        ["2", "Build waves: group pick rows by wave, sum units per item", "waveNumber,\n(reference, size)",
         "9,707 waves; median 24 units (one cart)"],
        ["3", "Date each wave: earliest creationDate of its orders", "waveNumber\n(Picking_Wave ↔ Customer_Order)",
         "Month for every wave; 77 order-only waves ignored"],
        ["4", "Place slots: layout location → (x, y) → nearest picking aisle", "Location ↔\noriginalLocation",
         "466 pick stops; 48–49 locations without coordinates dropped"],
        ["5", "Coverage rule: keep items that all four layouts hold", "(reference, size)",
         "2,907 items = 83.5 % of units; 642 empty waves dropped"],
        ["6", "Re-map: each wave item → every stop holding it in the layout being scored", "(reference, size) → stops",
         "Routing instance: pick any one copy of each item"],
        ["7", "Split by month (July = router validation)", "wave date",
         "Train Jan–Jul 6,627 waves; test Aug–Oct 2,438 waves"],
        ["8", "RBM input: binary vector of references in each training wave", "reference",
         "190 visible units"],
    ],
    "note": "Picking_Wave's own locations column (22 codes without coordinates) is not used: "
            "waves are always re-mapped onto a layout.",
}


def set_cell(cell, text, size, bold, color, fill, align):
    cell.fill.solid(); cell.fill.fore_color.rgb = fill
    cell.margin_left = cell.margin_right = Inches(0.05)
    cell.margin_top = cell.margin_bottom = Inches(0.025)
    cell.vertical_anchor = 3  # middle
    tf = cell.text_frame
    for k, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run(); r.text = line
        f = r.font; f.name = FONT; f.size = Pt(size if k == 0 else size - 1)
        f.bold = bold and k == 0; f.color.rgb = color


def placeholders(slide):
    title = number = None
    for sh in slide.shapes:
        if sh.is_placeholder and sh.has_text_frame:
            t = sh.text_frame.text.strip()
            if t.isdigit():
                number = sh
            elif t:
                title = sh
    return title, number


def set_text(shape, text):
    runs = [r for p in shape.text_frame.paragraphs for r in p.runs]
    runs[0].text = text
    for r in runs[1:]:
        r.text = ""


def fill(slide, spec):
    for sh in list(slide.shapes):
        if not sh.is_placeholder:
            sh._element.getparent().remove(sh._element)
    set_text(placeholders(slide)[0], spec["title"])
    rows, cols = len(spec["rows"]) + 1, len(spec["cols"])
    top, hh, rh = 2.2, 0.34, spec["rh"]
    gf = slide.shapes.add_table(rows, cols, Inches(0.75), Inches(top), Inches(sum(spec["widths"])),
                                Inches(hh + rh * (rows - 1)))
    tbl = gf._element.graphic.graphicData.tbl
    tbl.remove(tbl.tblPr); tbl.insert(0, tbl.makeelement(qn("a:tblPr"), {}))   # no theme table style
    t = gf.table
    for j, w in enumerate(spec["widths"]):
        t.columns[j].width = Inches(w)
    t.rows[0].height = Inches(hh)
    for i in range(1, rows):
        t.rows[i].height = Inches(rh)
    for j, h in enumerate(spec["cols"]):
        set_cell(t.cell(0, j), h, 12, True, WHITE, RED, 1 if j == 0 else 2)
    for i, row in enumerate(spec["rows"], 1):
        fill_c = WHITE if i % 2 else ALT
        for j, v in enumerate(row):
            first = j == 0
            bold = (first and spec["first_bold"]) or (first and not spec["first_bold"])
            align = 2 if (not spec["first_bold"] and first) else 1
            set_cell(t.cell(i, j), v, 11, bold, RED if (first and not spec["first_bold"]) else INK,
                     fill_c, align)
    y = top + hh + rh * (rows - 1) + 0.1
    tb = slide.shapes.add_textbox(Inches(0.75), Inches(y), Inches(8.5), Inches(0.45))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.alignment = 2
    r = p.add_run(); r.text = spec["note"]
    f = r.font; f.name = FONT; f.size = Pt(11.5); f.italic = True; f.color.rgb = INK


def main(src, dst):
    prs = Presentation(src)
    slides = list(prs.slides)
    pos, ref = next((k, s) for k, s in enumerate(slides)
                    if (placeholders(s)[0] is not None
                        and placeholders(s)[0].text_frame.text.strip().startswith(OLD_TITLE)))
    # slide B: same layout, copy of the placeholders, moved right after slide A
    new = prs.slides.add_slide(ref.slide_layout)
    for sh in list(new.shapes):
        sh._element.getparent().remove(sh._element)
    for sh in ref.shapes:
        if sh.is_placeholder:
            new.shapes._spTree.append(copy.deepcopy(sh._element))
    lst = prs.slides._sldIdLst
    el = list(lst)[-1]
    lst.remove(el); lst.insert(pos + 1, el)
    fill(ref, FILES)
    fill(new, JOINS)
    for k, s in enumerate(prs.slides, 1):
        num = placeholders(s)[1]
        # typed numbers only; a slide-number field (a:fld, no runs) updates itself
        if num is not None and num.text_frame.text.strip() != str(k) and \
                any(p.runs for p in num.text_frame.paragraphs):
            set_text(num, str(k))
    prs.save(dst)
    print("saved", dst, "- data-prep slides at", pos + 1, "and", pos + 2)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
