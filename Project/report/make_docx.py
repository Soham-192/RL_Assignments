"""Builds Project_Report.docx from the LaTeX sources of this report.

It understands the subset of LaTeX used in main.tex and chapters/*.tex
(chapters, sections, lists, booktabs tables, longtables, \\figw figures,
side-by-side figures, equations, \\cite, \\ref) and lays the document out
like the Amrita M.Tech template: Letter page, page border, Times New Roman
12 pt with 1.5 spacing, chapter name in the header, "Page | n" footer.

Run:  python make_docx.py      then open the .docx in Word and update fields
      (or run update_docx.ps1, which also exports a PDF).
"""
import os
import re

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

HERE = os.path.dirname(os.path.abspath(__file__))
import sys as _sys
OUT = os.path.join(HERE, _sys.argv[1] if len(_sys.argv) > 1 else "Project_Report.docx")
CHAPTERS = ["ch1_introduction", "ch2_literature", "ch3_requirements", "ch4_design",
            "ch5_implementation", "ch6_testing", "ch7_results", "ch8_conclusion"]
TEXT_WIDTH_IN = 8.5 - 1.25 - 1.25
BS = "\\"


# ----------------------------------------------------------------- reading
def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def strip_comments(s):
    return re.sub(r"(?<!\\)%.*", "", s)


def expand_inputs(s):
    def rep(m):
        p = os.path.join(HERE, m.group(1) + ("" if m.group(1).endswith(".tex") else ".tex"))
        return strip_comments(read(p))
    return re.sub(r"\\input\{([^}]*)\}", rep, s)


def braced(s, i):
    """s[i] == '{' -> (content, index after closing brace)."""
    assert s[i] == "{", s[i:i + 30]
    depth, j = 0, i
    while j < len(s):
        c = s[j]
        if c == "\\":
            j += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1
    raise ValueError("unbalanced: " + s[i:i + 60])


def optional(s, i):
    """s[i] == '[' -> (content, index after ']')."""
    if i < len(s) and s[i] == "[":
        j = s.index("]", i)
        return s[i + 1:j], j + 1
    return None, i


# ----------------------------------------------------------------- numbering
def fit_width(fname, width_in, max_h_in):
    """Width in inches that keeps the picture no taller than max_h_in (Word cannot float figures)."""
    from PIL import Image
    w, h = Image.open(os.path.join(HERE, "figures", fname)).size
    if fname in ("fig_architecture.png", "fig_navigation_graph.png") or fname.startswith("fig_route_"):
        max_h_in = 99
    return min(width_in, max_h_in * w / h)


class Numbers:
    def __init__(self):
        self.labels = {}
        self.cites = {}


def collect_citations(nums):
    bib = read(os.path.join(HERE, "chapters", "references.tex"))
    entries = re.findall(r"\\bibitem\{([^}]*)\}\s*\n(.*?)(?=\n\s*\n|\n\\end\{thebibliography\})", bib, re.S)
    for i, (key, text) in enumerate(entries, 1):
        nums.cites[key] = i
    return entries


# ----------------------------------------------------------------- inline LaTeX -> runs
GREEK = {"mu": "μ", "sigma": "σ", "alpha": "α", "Delta": "Δ", "sum": "Σ", "pi": "π", "tau": "τ", "theta": "θ",
         "gamma": "γ", "epsilon": "ε", "rho": "ρ", "phi": "ϕ", "psi": "ψ", "beta": "β", "lambda": "λ"}
SYMBOLS = {"rightarrow": "→", "cup": "∪", "cap": "∩", "le": "≤", "leq": "≤", "geq": "≥", "ge": "≥",
           "neq": "≠", "emptyset": "∅", "times": "×", "cos": "cos", "qquad": "    ", "quad": "  ",
           "ldots": "…", "dots": "…", "cdot": "·", "pm": "±", "in": "∈", "approx": "≈", "propto": "∝",
           "min": "min", "max": "max", "log": "log", "exp": "exp", "top": "ᵀ", "mid": " | ", "to": "→",
           "infty": "∞", "leftarrow": "←"}


class Run:
    __slots__ = ("text", "bold", "italic", "sup", "sub", "small")

    def __init__(self, text, bold=False, italic=False, sup=False, sub=False, small=False):
        self.text, self.bold, self.italic, self.sup, self.sub, self.small = text, bold, italic, sup, sub, small


def cite_text(keys, nums):
    ns = sorted(nums.cites[k.strip()] for k in keys.split(","))
    parts, i = [], 0
    while i < len(ns):
        j = i
        while j + 1 < len(ns) and ns[j + 1] == ns[j] + 1:
            j += 1
        parts.append(str(ns[i]) if j == i else (f"{ns[i]},{ns[j]}" if j == i + 1 else f"{ns[i]}–{ns[j]}"))
        i = j + 1
    return "[" + ", ".join(parts) + "]"


def inline(s, nums, bold=False, italic=False, math=False, sup=False, sub=False, small=False):
    """Converts a LaTeX fragment into a list of Runs."""
    out = []

    def emit(t, **kw):
        if not t:
            return
        args = dict(bold=bold, italic=italic, sup=sup, sub=sub, small=small)
        args.update(kw)
        out.append(Run(t, **args))

    i, buf = 0, []

    def flush():
        if buf:
            emit("".join(buf))
            buf.clear()

    while i < len(s):
        c = s[i]
        if c == "\\":
            m = re.match(r"\\([A-Za-z]+)\*?", s[i:])
            if not m:  # escaped char or spacing command
                nxt = s[i + 1] if i + 1 < len(s) else ""
                if nxt in "%&#_${}":
                    buf.append(nxt)
                elif nxt == ",":
                    buf.append("\u2009")
                elif nxt == "\\":
                    buf.append(" ")
                elif nxt in " ;:!":
                    buf.append(" ")
                elif nxt == "-":
                    pass  # discretionary hyphen
                elif nxt in "'\"`^~":
                    # accents: \"u \'e
                    base = s[i + 2] if i + 2 < len(s) else ""
                    if base == "{":
                        arg, j = braced(s, i + 2)
                        base, end = arg, j
                    else:
                        end = i + 3
                    acc = {"\"": "\u0308", "'": "\u0301", "`": "\u0300", "^": "\u0302", "~": "\u0303"}[nxt]
                    buf.append(base + acc)
                    i = end
                    continue
                i += 2
                continue
            cmd = m.group(1)
            j = i + len(m.group(0))
            if cmd in ("textbf", "textit", "emph", "texttt", "mathrm", "text", "mathbf", "textsc",
                       "MakeUppercase", "mbox", "textsuperscript", "operatorname"):
                arg, j = braced(s, j)
                flush()
                if cmd == "MakeUppercase":
                    out.extend(inline(arg.upper(), nums, bold, italic, math, sup, sub, small))
                elif cmd == "textsuperscript":
                    out.extend(inline(arg, nums, bold, italic, False, True, sub, small))
                else:
                    out.extend(inline(arg, nums, bold or cmd in ("textbf", "mathbf"),
                                      italic or cmd in ("textit", "emph"),
                                      math and cmd not in ("text", "mathrm", "textbf"), sup, sub, small))
                i = j
                continue
            if cmd in ("cite", "citep", "citet"):
                arg, j = braced(s, j)
                buf.append(cite_text(arg, nums))
                i = j
                continue
            if cmd == "ref":
                arg, j = braced(s, j)
                buf.append(nums.labels.get(arg, "??"))
                i = j
                continue
            if cmd in ("label", "phantomsection", "smallskip", "medskip", "footnotesize", "small",
                       "normalsize", "centering", "raggedright", "selectfont", "noindent", "hfill",
                       "left", "right", "bigl", "bigr", "Bigl", "Bigr", "displaystyle", "ttfamily",
                       "sloppy", "par", "allowbreak", "relax", "protect"):
                if cmd == "label":
                    _, j = braced(s, j)
                i = j
                continue
            if cmd == "ns":
                flush()
                emit("ns", sup=True)
                i = j
                continue
            if cmd == "frac":
                a, j = braced(s, j)
                b, j = braced(s, j)
                flush()
                out.extend(inline("(" + a + ")/(" + b + ")" if len(b) > 2 else a + "/" + b, nums, bold, italic, True, sup, sub, small))
                i = j
                continue
            if cmd in ("hat", "bar"):
                arg, j = braced(s, j)
                buf.append("".join(r.text for r in inline(arg, nums, math=True)) + ("\u0302" if cmd == "hat" else "\u0304"))
                i = j
                continue
            if cmd in ("mathbb",):
                arg, j = braced(s, j)
                buf.append(arg)
                i = j
                continue
            if cmd in GREEK:
                buf.append(GREEK[cmd])
            elif cmd in SYMBOLS:
                buf.append(SYMBOLS[cmd])
            elif cmd == "linewidth":
                pass
            else:
                buf.append("")  # unknown command: drop it
            i = j
            continue
        if c == "$":
            j = s.index("$", i + 1)
            flush()
            out.extend(inline(s[i + 1:j], nums, bold, italic, True, sup, sub, small))
            i = j + 1
            continue
        if math and c in "^_":
            flush()
            if s[i + 1] == "{":
                arg, j = braced(s, i + 1)
            else:
                m = re.match(r"\\[A-Za-z]+|.", s[i + 1:])
                arg, j = m.group(0), i + 1 + len(m.group(0))
            out.extend(inline(arg, nums, bold, italic, True, c == "^", c == "_", small))
            i = j
            continue
        if c in "{}":
            i += 1
            continue
        if c == "~":
            buf.append("\u00a0")
            i += 1
            continue
        if s.startswith("---", i):
            buf.append("—")
            i += 3
            continue
        if s.startswith("--", i):
            buf.append("–")
            i += 2
            continue
        if s.startswith("``", i):
            buf.append("“")
            i += 2
            continue
        if s.startswith("''", i):
            buf.append("”")
            i += 2
            continue
        if c == "`":
            buf.append("‘")
            i += 1
            continue
        if c == "'" and not math:
            buf.append("’")
            i += 1
            continue
        if c in "\n\t":
            buf.append(" ")
            i += 1
            continue
        if math and c == " ":
            buf.append(" ")
            i += 1
            continue
        buf.append(c)
        i += 1
    flush()
    # collapse doubled spaces across runs
    for r in out:
        r.text = re.sub(r" {2,}", " ", r.text)
    return out


# ----------------------------------------------------------------- block parser
def split_rows(body):
    body = re.sub(r"\\(toprule|midrule|bottomrule|endfirsthead|endhead|endfoot|hline)", "", body)
    body = re.sub(r"\\cmidrule(\([^)]*\))?\{[^}]*\}", "", body)
    body = re.sub(r"\\addlinespace(\[[^\]]*\])?", "", body)
    rows = []
    for raw in re.split(r"\\\\\*?", body):
        raw = raw.strip()
        if not raw:
            continue
        cells, depth, cur = [], 0, []
        k = 0
        while k < len(raw):
            ch = raw[k]
            if ch == "\\" and k + 1 < len(raw):
                cur.append(raw[k:k + 2]); k += 2; continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            if ch == "&" and depth == 0:
                cells.append("".join(cur)); cur = []
            else:
                cur.append(ch)
            k += 1
        cells.append("".join(cur))
        rows.append([c.strip() for c in cells])
    return rows


def parse_cell(c):
    """Returns (span, text) for \\multicolumn cells."""
    m = re.match(r"\\multicolumn\{(\d+)\}", c)
    if m:
        _, k = braced(c, m.end())
        inner, _ = braced(c, k)
        return int(m.group(1)), inner
    return 1, c


def colspec_count(spec):
    spec = re.sub(r"@\{[^}]*\}", "", spec)
    spec = re.sub(r"\*\{(\d+)\}\{(\w)\}", lambda m: m.group(2) * int(m.group(1)), spec)
    spec = re.sub(r"p\{[^}]*\}", "p", spec)
    return len(re.findall(r"[lcrp]", spec)), spec


def parse_blocks(src, nums, chapter_counter):
    """Returns a list of block dicts in document order."""
    blocks = []
    i = 0
    para = []

    def end_para():
        t = " ".join(x.strip() for x in para).strip()
        para.clear()
        if t:
            blocks.append({"type": "p", "text": t})

    lines = src.split("\n")
    n = len(lines)
    li = 0
    while li < n:
        line = lines[li]
        st = line.strip()
        if not st:
            end_para(); li += 1; continue
        if st.startswith(BS + "clearpage") or st.startswith(BS + "input"):
            li += 1; continue
        m = re.match(r"\\(chapter|section|subsection|subsubsection)\*?(\[[^\]]*\])?\{", st)
        if m:
            end_para()
            title, k = braced(st, m.end() - 1)
            rest = st[k:]
            lab = re.search(r"\\label\{([^}]*)\}", rest)
            blocks.append({"type": m.group(1), "title": title, "label": lab.group(1) if lab else None})
            li += 1; continue
        if st.startswith(BS + "figw"):
            end_para()
            k = len(BS + "figw")
            width, k = optional(st, k)
            fname, k = braced(st, k)
            cap, k = braced(st, k)
            blocks.append({"type": "figure", "files": [fname], "width": float(width or 1.0),
                           "caption": cap, "label": "fig:" + fname})
            li += 1; continue
        m = re.match(r"\\begin\{(itemize|enumerate|description|table|figure|equation|longtable|quote)\}", st)
        if m or st.startswith("{" + BS + "small") or st.startswith("{" + BS + "footnotesize"):
            end_para()
            env = m.group(1) if m else "longtable"
            # gather the whole environment
            depth_env = 0
            buf = []
            target = env
            while li < n:
                l2 = lines[li]
                buf.append(l2)
                depth_env += len(re.findall(r"\\begin\{" + target + r"\}", l2))
                depth_env -= len(re.findall(r"\\end\{" + target + r"\}", l2))
                li += 1
                if depth_env == 0 and re.search(r"\\end\{" + target + r"\}", l2):
                    break
            # a wrapping "{\small ... }" around a longtable ends on the next line
            if not m and li < n and lines[li].strip() == "}":
                li += 1
            body = "\n".join(buf)
            blocks.append(parse_env(env, body))
            continue
        para.append(line)
        li += 1
    end_para()
    return blocks


def parse_env(env, body):
    if env in ("itemize", "enumerate", "description"):
        inner = re.sub(r"^\s*\\begin\{\w+\}(\[[^\]]*\])?", "", body, count=1)
        inner = re.sub(r"\\end\{\w+\}\s*$", "", inner.strip())
        items = []
        for part in re.split(r"\\item", inner)[1:]:
            label, k = optional(part.lstrip(), 0)
            text = part.lstrip()[k:] if label is not None else part
            items.append((label, " ".join(text.split())))
        return {"type": "list", "kind": env, "items": items, "raw": body}
    if env == "equation":
        inner = re.search(r"\\begin\{equation\}(.*)\\end\{equation\}", body, re.S).group(1)
        lab = re.search(r"\\label\{([^}]*)\}", inner)
        inner = re.sub(r"\\label\{[^}]*\}", "", inner)
        return {"type": "equation", "math": " ".join(inner.split()), "label": lab.group(1) if lab else None}
    if env == "quote":
        inner = re.search(r"\\begin\{quote\}(.*)\\end\{quote\}", body, re.S).group(1)
        return {"type": "quote", "text": inner}
    if env == "figure":
        files = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{figures/([^}]*)\}", body)
        cap_i = body.index(BS + "caption{") + len(BS + "caption")
        cap, _ = braced(body, cap_i)
        lab = re.search(r"\\label\{([^}]*)\}", body)
        if not files:  # boxed text figure (RAG flow)
            mp = re.search(r"\\begin\{minipage\}\{[^}]*\}(.*?)\\end\{minipage\}", body, re.S).group(1)
            mp = re.sub(r"\\(centering|small)", "", mp)
            return {"type": "boxfig", "text": " ".join(mp.split()), "caption": cap, "label": lab.group(1) if lab else None}
        widths = [float(x) for x in re.findall(r"\\includegraphics\[width=([0-9.]+)\\linewidth\]", body)]
        return {"type": "figure", "files": files, "width": 0.95, "caption": cap,
                "widths": widths if len(widths) == len(files) else None,
                "label": lab.group(1) if lab else None}
    if env in ("table", "longtable"):
        cap_i = body.index(BS + "caption{") + len(BS + "caption")
        cap, _ = braced(body, cap_i)
        lab = re.search(r"\\label\{([^}]*)\}", body)
        if env == "table":
            tm = re.search(r"\\begin\{tabular\}\{", body)
            spec, k = braced(body, tm.end() - 1)
            end = body.index(BS + "end{tabular}")
            rows_src = body[k:end]
            after = body[end + len(BS + "end{tabular}"):]
            note = re.search(r"\\footnotesize(.*?)\\end\{table\}", after, re.S)
            note = note.group(1).strip() if note else None
            if note:
                note = note.rstrip().rstrip("}").strip()
        else:
            tm = re.search(r"\\begin\{longtable\}\{", body)
            spec, k = braced(body, tm.end() - 1)
            end = body.index(BS + "end{longtable}")
            seg = body[k:end]
            seg = seg[seg.index(BS + "endfoot") + len(BS + "endfoot"):] if BS + "endfoot" in seg else seg
            # header row = first row after \toprule in the first-head block
            head_src = body[k:body.index(BS + "endfirsthead")] if BS + "endfirsthead" in body else ""
            head_src = re.sub(r"\\caption\{.*?\}\\label\{[^}]*\}\\\\", "", head_src, flags=re.S)
            head_src = re.sub(r"\\caption\{.*?\}\\\\", "", head_src, flags=re.S)
            rows_src = head_src + "\\\\" + seg
            note = None
        ncols, spec_clean = colspec_count(spec)
        rows = split_rows(rows_src)
        rows = [r for r in rows if any(c.strip() for c in r)]
        pw = [float(x) for x in re.findall(r"p\{([\d.]+)in\}", spec)]
        aligns = re.findall(r"[lcrp]", spec_clean)
        return {"type": "table", "caption": cap, "label": lab.group(1) if lab else None, "rows": rows,
                "ncols": ncols, "aligns": aligns, "pwidths": pw if len(pw) == ncols else None, "note": note,
                "long": env == "longtable"}
    raise ValueError(env)


# ----------------------------------------------------------------- docx helpers
def set_cell_border(cell, **kw):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = tcPr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tcPr.append(borders)
    for edge, (sz, val) in kw.items():
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), val)
        el.set(qn("w:sz"), str(sz))
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "000000")
        borders.append(el)


def add_field(paragraph, instr, placeholder=""):
    r = paragraph.add_run()
    fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), "begin"); r._r.append(fc)
    r2 = paragraph.add_run()
    it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = instr; r2._r.append(it)
    r3 = paragraph.add_run()
    fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), "separate"); r3._r.append(fc)
    r4 = paragraph.add_run(placeholder)
    r5 = paragraph.add_run()
    fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), "end"); r5._r.append(fc)
    return r4


def page_border(section):
    sectPr = section._sectPr
    for old in sectPr.findall(qn("w:pgBorders")):
        sectPr.remove(old)
    pb = OxmlElement("w:pgBorders")
    pb.set(qn("w:offsetFrom"), "page")
    for edge in ("top", "left", "bottom", "right"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single"); el.set(qn("w:sz"), "12"); el.set(qn("w:space"), "24"); el.set(qn("w:color"), "000000")
        pb.append(el)
    # pgBorders must come after pgMar / before cols etc.; insert after pgMar
    pgMar = sectPr.find(qn("w:pgMar"))
    pgMar.addnext(pb)


def page_numbering(section, fmt, start=None):
    sectPr = section._sectPr
    pg = sectPr.find(qn("w:pgNumType"))
    if pg is None:
        pg = OxmlElement("w:pgNumType")
        sectPr.append(pg)
    pg.set(qn("w:fmt"), fmt)
    if start is not None:
        pg.set(qn("w:start"), str(start))
    elif pg.get(qn("w:start")) is not None:
        del pg.attrib[qn("w:start")]


def clear_tabs(par):
    from docx.enum.text import WD_TAB_ALIGNMENT
    ts = par.paragraph_format.tab_stops
    ts.add_tab_stop(Inches(3.25), alignment=WD_TAB_ALIGNMENT.CLEAR)
    ts.add_tab_stop(Inches(6.5), alignment=WD_TAB_ALIGNMENT.CLEAR)
    ts.add_tab_stop(Inches(TEXT_WIDTH_IN), alignment=WD_TAB_ALIGNMENT.RIGHT)


def setup_section(section):
    section.page_width, section.page_height = Inches(8.5), Inches(11)
    section.top_margin, section.bottom_margin = Inches(1.25), Inches(1.15)
    section.left_margin, section.right_margin = Inches(1.25), Inches(1.25)
    section.header_distance = Inches(0.6)
    section.footer_distance = Inches(0.5)


def add_runs(par, runs, size=None, font=None):
    for r in runs:
        rr = par.add_run(r.text)
        rr.bold = r.bold or None
        rr.italic = r.italic or None
        if r.sup:
            rr.font.superscript = True
        if r.sub:
            rr.font.subscript = True
        if size:
            rr.font.size = Pt(size)
        elif r.small:
            rr.font.size = Pt(10)
        if font:
            rr.font.name = font


def body_par(doc, style=None, align=WD_ALIGN_PARAGRAPH.JUSTIFY, spacing=1.5, after=3, before=0):
    p = doc.add_paragraph(style=style)
    pf = p.paragraph_format
    pf.alignment = align
    pf.line_spacing = spacing
    pf.space_after = Pt(after)
    pf.space_before = Pt(before)
    return p


# ----------------------------------------------------------------- document builder
class Builder:
    def __init__(self):
        self.doc = Document()
        self.nums = Numbers()
        self.bib = collect_citations(self.nums)
        self._styles()

    def _styles(self):
        st = self.doc.styles
        normal = st["Normal"]
        normal.font.name = "Times New Roman"
        normal.font.size = Pt(12)
        normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        for name, size, align in (("Heading 1", 16, WD_ALIGN_PARAGRAPH.CENTER), ("Heading 2", 12, None),
                                  ("Heading 3", 12, None)):
            h = st[name]
            h.font.name = "Times New Roman"
            h.font.size = Pt(size)
            h.font.bold = True
            h.font.italic = False
            h.font.color.rgb = RGBColor(0, 0, 0)
            rpr = h.element.get_or_add_rPr()
            fonts = rpr.find(qn("w:rFonts"))
            if fonts is None:
                fonts = OxmlElement("w:rFonts"); rpr.append(fonts)
            for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
                fonts.set(qn(a), "Times New Roman")
            for a in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
                if fonts.get(qn(a)) is not None:
                    del fonts.attrib[qn(a)]
            pf = h.paragraph_format
            pf.space_before = Pt(12 if name != "Heading 1" else 0)
            pf.space_after = Pt(6 if name != "Heading 1" else 18)
            pf.keep_with_next = True
            pf.line_spacing = 1.15
            if align is not None:
                pf.alignment = align
        from docx.enum.style import WD_STYLE_TYPE
        for name in ("Figure Caption", "Table Caption"):
            s = st.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
            s.base_style = st["Normal"]
            s.font.bold = True
            s.font.size = Pt(12)
            s.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
            s.paragraph_format.space_before = Pt(4)
            s.paragraph_format.space_after = Pt(10 if name == "Figure Caption" else 4)
            s.paragraph_format.keep_with_next = name == "Table Caption"
        for lvl in (1, 2, 3):
            try:
                t = st[f"TOC {lvl}"]
            except KeyError:
                t = st.add_style(f"TOC {lvl}", WD_STYLE_TYPE.PARAGRAPH)
            t.font.name = "Times New Roman"
            t.font.size = Pt(12)
            t.paragraph_format.space_after = Pt(0)
            t.paragraph_format.line_spacing = 1.0

    # ---------------- numbering pass
    def number(self, chapters):
        ch = 0
        for blocks in chapters:
            sec = sub = fig = tab = eq = 0
            for b in blocks:
                t = b["type"]
                if t == "chapter":
                    ch += 1; sec = sub = fig = tab = eq = 0
                    b["num"] = str(ch)
                elif t == "section":
                    sec += 1; sub = 0; b["num"] = f"{ch}.{sec}"
                elif t == "subsection":
                    sub += 1; b["num"] = f"{ch}.{sec}.{sub}"
                elif t in ("figure", "boxfig"):
                    fig += 1; b["num"] = f"{ch}.{fig}"
                elif t == "table":
                    tab += 1; b["num"] = f"{ch}.{tab}"
                elif t == "equation":
                    eq += 1; b["num"] = f"{ch}.{eq}"
                else:
                    continue
                if b.get("label"):
                    self.nums.labels[b["label"]] = b["num"]

    # ---------------- page furniture
    def front_footer(self, section):
        section.footer.is_linked_to_previous = False
        section.header.is_linked_to_previous = False
        for p in section.header.paragraphs:
            p.text = ""
        p = section.footer.paragraphs[0]
        p.text = ""
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_field(p, "PAGE", "i")

    def main_furniture(self, section, chapter_title):
        section.header.is_linked_to_previous = False
        section.footer.is_linked_to_previous = False
        hp = section.header.paragraphs[0]
        hp.text = ""
        clear_tabs(hp)
        r = hp.add_run(chapter_title + "\t" + "December 2026")
        r.font.name = "Calibri"; r.font.size = Pt(11)
        fp = section.footer.paragraphs[0]
        fp.text = ""
        clear_tabs(fp)
        r = fp.add_run("Dept. of CSE, ASC, Bengaluru\tPage | ")
        r.font.name = "Calibri"; r.font.size = Pt(11)
        fr = add_field(fp, "PAGE", "1")
        fr.font.name = "Calibri"; fr.font.size = Pt(11)

    def new_section(self, kind):
        s = self.doc.add_section(WD_SECTION.NEW_PAGE)
        setup_section(s)
        page_border(s)
        return s

    def front_heading(self, text):
        p = self.doc.add_paragraph(text, style="Heading 1")
        return p

    # ---------------- title page and front matter
    def title_page(self):
        s = self.doc.sections[0]
        setup_section(s)
        page_border(s)
        page_numbering(s, "lowerRoman", 1)
        self.front_footer(s)
        d = self.doc
        title = ["Energy-Based Models and Reinforcement Learning", "for Storage Assignment, Order Batching and",
                 "Picker Routing in a Footwear Warehouse"]

        def line(text, size=12, bold=False, italic=False, before=0, after=0):
            p = d.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(before)
            p.paragraph_format.space_after = Pt(after)
            r = p.add_run(text)
            r.font.size = Pt(size); r.bold = bold; r.italic = italic
            return p
        line("", before=40)
        for t in title:
            line(t, 14, True)
        line("A PROJECT REPORT", before=10)
        line("Submitted by", 14, True, True, before=10)
        for roll, name in (("BL.SC.P2DSC25025", "Soham Ghosh"), ("BL.SC.P2DSC25026", "Sai Pranav")):
            p = line("", before=8)
            p.paragraph_format.tab_stops.add_tab_stop(Inches(3.45))
            p.paragraph_format.left_indent = Inches(1.35)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(roll + "\t" + name); r.font.size = Pt(13)
        line("as part of the course completion for", 14, True, True, before=14)
        line("Reinforcement Learning (24DS742)", 14, True, True, before=13)
        line("III Semester", before=13)
        line("MASTER OF TECHNOLOGY", 15, True, before=13)
        line("IN", 10, before=10)
        line("COMPUTER SCIENCE AND ENGINEERING", before=10)
        p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(8)
        p.add_run().add_picture(os.path.join(HERE, "amrita_logo.png"), width=Inches(1.75))
        line("AMRITA SCHOOL OF COMPUTING, BENGALURU", before=13)
        line("AMRITA VISHWA VIDYAPEETHAM", 14, before=13)
        line("BENGALURU 560 035", before=13)
        line("DECEMBER 2026", before=8)

    def front_text_chapter(self, title, paragraphs, first_indent=False):
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
        self.front_heading(title)
        for ptxt in paragraphs:
            p = body_par(self.doc)
            if first_indent:
                p.paragraph_format.first_line_indent = Inches(0.5)
            add_runs(p, inline(ptxt, self.nums))

    def lists(self):
        d = self.doc
        for title, instr in (("TABLE OF CONTENTS", 'TOC \\o "1-2" \\h \\z \\u'),
                             ("LIST OF FIGURES", 'TOC \\h \\z \\t "Figure Caption,1"'),
                             ("LIST OF TABLES", 'TOC \\h \\z \\t "Table Caption,1"')):
            d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
            if title == "TABLE OF CONTENTS":
                p = d.add_paragraph(title)
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.runs[0].bold = True; p.runs[0].font.size = Pt(14)
            else:
                self.front_heading(title)
            p = d.add_paragraph()
            add_field(p, instr, "Right-click and choose Update Field to build this list.")

    def abbreviations(self, rows):
        d = self.doc
        d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
        self.front_heading("LIST OF ABBREVIATIONS")
        t = d.add_table(rows=0, cols=2)
        for a, b in rows:
            cells = t.add_row().cells
            cells[0].width, cells[1].width = Inches(1.5), Inches(4.0)
            add_runs(cells[0].paragraphs[0], inline(a, self.nums))
            add_runs(cells[1].paragraphs[0], inline(b, self.nums))

    # ---------------- body
    def chapter(self, blocks):
        title = blocks[0]["title"]
        s = self.new_section("main")
        if blocks[0]["num"] == "1":
            page_numbering(s, "decimal", 1)
        else:
            page_numbering(s, "decimal")
        self.main_furniture(s, title)
        p = self.doc.add_paragraph(style="Heading 1")
        r = p.add_run(f"CHAPTER - {blocks[0]['num']}")
        r.add_break()
        p.add_run(title.upper())
        for b in blocks[1:]:
            getattr(self, "b_" + b["type"])(b)

    def b_section(self, b):
        p = self.doc.add_paragraph(style="Heading 2")
        add_runs(p, inline(f"{b['num']}  " + b["title"], self.nums))

    def b_subsection(self, b):
        p = self.doc.add_paragraph(style="Heading 3")
        add_runs(p, inline(f"{b['num']}  " + b["title"], self.nums))

    def b_p(self, b):
        p = body_par(self.doc)
        add_runs(p, inline(b["text"], self.nums))

    def b_quote(self, b):
        for line in re.split(r"\\\\", b["text"]):
            line = line.strip()
            if not line:
                continue
            p = body_par(self.doc, align=WD_ALIGN_PARAGRAPH.LEFT, spacing=1.0, after=0)
            p.paragraph_format.left_indent = Inches(0.4)
            add_runs(p, inline(line, self.nums), size=10, font="Courier New")
        self.doc.paragraphs[-1].paragraph_format.space_after = Pt(8)

    def b_list(self, b):
        kind = b["kind"]
        label_m = re.search(r"label=([^,\]]*)", b["raw"])
        for idx, (label, text) in enumerate(b["items"], 1):
            if kind == "itemize":
                p = body_par(self.doc, style="List Bullet", after=3)
                add_runs(p, inline(text, self.nums))
                continue
            p = body_par(self.doc, after=3)
            p.paragraph_format.left_indent = Inches(0.5 if kind == "enumerate" else 0.4)
            p.paragraph_format.first_line_indent = Inches(-0.35)
            if kind == "description":
                add_runs(p, [Run(label + "  ", bold=True)])
                p.paragraph_format.left_indent = Inches(0.6)
                p.paragraph_format.first_line_indent = Inches(-0.6)
            else:
                if label_m:
                    lab = label_m.group(1).replace(BS + "arabic*", str(idx)).replace("}", "")
                    bold = BS + "textbf" in lab
                    lab = lab.replace(BS + "textbf{", "")
                    if "Objective" in lab:
                        p.paragraph_format.left_indent = Inches(1.2)
                        p.paragraph_format.first_line_indent = Inches(-1.2)
                    add_runs(p, [Run(lab + "  ", bold=bold)])
                else:
                    add_runs(p, [Run(f"{idx}.  ")])
            add_runs(p, inline(text, self.nums))

    def b_equation(self, b):
        p = body_par(self.doc, align=WD_ALIGN_PARAGRAPH.CENTER, after=6, before=4)
        p.paragraph_format.tab_stops.add_tab_stop(Inches(TEXT_WIDTH_IN), alignment=2)
        add_runs(p, inline("$" + b["math"] + "$", self.nums))
        p.add_run(f"\t({b['num']})")

    def caption(self, kind, num, text):
        style = "Figure Caption" if kind == "fig" else "Table Caption"
        p = self.doc.add_paragraph(style=style)
        p.paragraph_format.line_spacing = 1.15
        add_runs(p, [Run(("Fig. " if kind == "fig" else "Table ") + num + ": ", bold=True)] +
                 [Run(r.text, True, r.italic, r.sup, r.sub) for r in inline(text, self.nums)])

    def b_figure(self, b):
        files = b["files"]
        if len(files) == 1:
            p = self.doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.space_before = Pt(6)
            p.add_run().add_picture(os.path.join(HERE, "figures", files[0]),
                                    width=Inches(fit_width(files[0], TEXT_WIDTH_IN * min(b["width"], 1.0), 4.6)))
        else:  # panels stacked vertically, each near full width (as in the LaTeX)
            widths = b.get("widths") or [0.75] * len(files)
            for k, f in enumerate(files):
                p = self.doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.keep_with_next = True
                p.paragraph_format.space_before = Pt(6)
                p.add_run().add_picture(os.path.join(HERE, "figures", f),
                                        width=Inches(fit_width(f, TEXT_WIDTH_IN * min(widths[k], 1.0), 2.6)))
                p2 = self.doc.add_paragraph()
                p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p2.paragraph_format.keep_with_next = k == len(files) - 1  # panels may split across pages
                p2.paragraph_format.space_after = Pt(0)
                p2.add_run(f"({chr(97 + k)})")
        self.caption("fig", b["num"], b["caption"])

    def b_boxfig(self, b):
        t = self.doc.add_table(rows=1, cols=1)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        c = t.cell(0, 0)
        for edge in ("top", "left", "bottom", "right"):
            set_cell_border(c, **{edge: (6, "single")})
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_runs(p, inline(b["text"], self.nums), size=11)
        self.caption("fig", b["num"], b["caption"])

    def b_table(self, b):
        self.caption("tab", b["num"], b["caption"])
        rows = b["rows"]
        ncols = b["ncols"]
        small = b.get("long") or ncols >= 7
        size = 8 if ncols >= 12 else (9 if ncols >= 7 or small else 10)
        t = self.doc.add_table(rows=0, cols=ncols)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = True
        header_rows = 0
        # header rows: rows before the first row whose first cell is not bold/empty header style
        for ri, row in enumerate(rows):
            if all(c.strip() == "" or c.strip().startswith(BS + "textbf") or BS + "multicolumn" in c for c in row):
                header_rows = ri + 1
            else:
                break
        for ri, row in enumerate(rows):
            cells = t.add_row().cells
            col = 0
            for cell_src in row:
                span, txt = parse_cell(cell_src)
                if col >= ncols:
                    break
                c = cells[col]
                if span > 1:
                    c = c.merge(cells[min(col + span - 1, ncols - 1)])
                p = c.paragraphs[0]
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.0
                al = b["aligns"][col] if col < len(b["aligns"]) else "l"
                if span > 1 and ri < header_rows:
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                elif span > 1:
                    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                else:
                    p.alignment = {"r": WD_ALIGN_PARAGRAPH.RIGHT, "c": WD_ALIGN_PARAGRAPH.CENTER}.get(al, WD_ALIGN_PARAGRAPH.LEFT)
                runs = inline(txt, self.nums)
                if ri < header_rows:
                    for r in runs:
                        r.bold = True
                add_runs(p, runs, size=size)
                col += span
            # booktabs-like rules
            for c in cells:
                if ri == 0:
                    set_cell_border(c, top=(12, "single"))
                if ri == header_rows - 1:
                    set_cell_border(c, bottom=(6, "single"))
                if ri == len(rows) - 1:
                    set_cell_border(c, bottom=(12, "single"))
            if ri < header_rows:
                trPr = t.rows[ri]._tr.get_or_add_trPr()
                th = OxmlElement("w:tblHeader"); th.set(qn("w:val"), "true"); trPr.append(th)
        widths = b["pwidths"]
        if not widths:
            # every column gets room for its longest word; the rest is shared
            # in proportion to how much longer its entries are than that word
            cw = size * 0.52 / 72  # average character width in inches
            longest, word = [1] * ncols, [1] * ncols
            for row in rows:
                col = 0
                for cell_src in row:
                    span, txt = parse_cell(cell_src)
                    if span == 1 and col < ncols:
                        plain = "".join(r.text for r in inline(txt, self.nums))
                        word[col] = max(word[col], max((len(w) for w in plain.split()), default=0))
                        longest[col] = max(longest[col], min(len(plain), 40))
                    col += span
            minw = [(w + 1) * cw + 0.09 for w in word]
            if sum(minw) >= TEXT_WIDTH_IN:
                widths = [TEXT_WIDTH_IN * m / sum(minw) for m in minw]
            else:
                extra = TEXT_WIDTH_IN - sum(minw)
                want = [max(0, l - w) for l, w in zip(longest, word)]
                tw = sum(want) or 1
                widths = [m + extra * x / tw for m, x in zip(minw, want)]
        else:
            # source widths, but never narrower than a column's longest header word
            head = rows[0] if rows else []
            cw = size * 0.52 / 72
            need = [(max((len(w) for w in "".join(r.text for r in inline(parse_cell(c)[1], self.nums)).split()), default=1) + 1) * cw + 0.09
                    for c in head] + [0] * ncols
            widths = [max(w, need[k]) for k, w in enumerate(widths)]
            scale = TEXT_WIDTH_IN / sum(widths)
            widths = [w * min(1.0, scale) for w in widths]
        t.autofit = False
        grid = t._tbl.tblGrid
        for k, gc in enumerate(grid.findall(qn("w:gridCol"))):
            if k < len(widths):
                gc.set(qn("w:w"), str(int(widths[k] * 1440)))
        for row in t.rows:
            for k, c in enumerate(row.cells):
                if k < len(widths):
                    c.width = Inches(widths[k])
        # compact cell margins; full text width unless the source fixed the widths
        tblPr = t._tbl.tblPr
        tblW = tblPr.find(qn("w:tblW"))
        if tblW is None:
            tblW = OxmlElement("w:tblW"); tblPr.append(tblW)
        tblW.set(qn("w:type"), "dxa"); tblW.set(qn("w:w"), str(int(sum(widths) * 1440)))
        mar = OxmlElement("w:tblCellMar")
        for edge, v in (("left", 40), ("right", 40)):
            el = OxmlElement(f"w:{edge}"); el.set(qn("w:w"), str(v)); el.set(qn("w:type"), "dxa"); mar.append(el)
        tblPr.append(mar)
        if b["note"]:
            p = body_par(self.doc, align=WD_ALIGN_PARAGRAPH.LEFT, spacing=1.0, after=8, before=2)
            add_runs(p, inline(b["note"], self.nums), size=10)
        else:
            sp = self.doc.add_paragraph()
            sp.paragraph_format.space_after = Pt(4)
            sp.paragraph_format.line_spacing = 1.0

    # ---------------- references
    def references(self):
        s = self.new_section("main")
        page_numbering(s, "decimal")
        self.main_furniture(s, "References")
        self.doc.add_paragraph("REFERENCES", style="Heading 1")
        for i, (key, text) in enumerate(self.bib, 1):
            p = body_par(self.doc, align=WD_ALIGN_PARAGRAPH.JUSTIFY, spacing=1.0, after=4)
            p.paragraph_format.left_indent = Inches(0.45)
            p.paragraph_format.first_line_indent = Inches(-0.45)
            add_runs(p, [Run(f"[{i}].\t")] + inline(" ".join(text.split()), self.nums), size=11)
            p.paragraph_format.tab_stops.add_tab_stop(Inches(0.45))

    def save(self):
        settings = self.doc.settings.element
        uf = OxmlElement("w:updateFields"); uf.set(qn("w:val"), "true")
        settings.append(uf)
        self.doc.save(OUT)


def main():
    main_tex = strip_comments(read(os.path.join(HERE, "main.tex")))
    ack = re.search(r"\\frontchapter\{ACKNOWLEDGEMENTS\}\s*\\begin\{spacing\}\{1.5\}(.*?)\\end\{spacing\}", main_tex, re.S).group(1)
    ack = ack.replace(BS + "setlength{" + BS + "parindent}{0.5in}", "").replace(BS + "leavevmode" + BS + "hspace*{0.5in}", "")
    ack = ack.replace(BS + "guidename", "Dr. Bharath K P")
    abstract = re.search(r"\\frontchapter\{ABSTRACT\}\s*\\begin\{spacing\}\{1.5\}(.*?)\\end\{spacing\}", main_tex, re.S).group(1)

    b = Builder()
    chapters = []
    for ch in CHAPTERS:
        src = expand_inputs(strip_comments(read(os.path.join(HERE, "chapters", ch + ".tex"))))
        chapters.append(parse_blocks(src, b.nums, None))
    b.number(chapters)

    b.title_page()
    b.front_text_chapter("ACKNOWLEDGEMENTS", [x for x in re.split(r"\n\s*\n", ack) if x.strip()], first_indent=True)
    b.front_text_chapter("ABSTRACT", [x for x in re.split(r"\n\s*\n", abstract) if x.strip()])
    b.lists()
    for blocks in chapters:
        b.chapter(blocks)
    b.references()
    b.save()
    print("saved", OUT)


if __name__ == "__main__":
    main()
