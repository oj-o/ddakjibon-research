"""Build papers/*.md into editable Word files output/논문/*.docx (no PDF for now: the researcher asked for editable drafts).
Real Word styles are used (Title, Heading 1–3, List Bullet/Number, Table Grid), so the files can be edited and restyled freely.
Usage: paper_build.py [papers/02_….md ...]   (no argument: every papers/[0-9]*.md)"""
import re, sys
from pathlib import Path
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Pt, Mm

FONT = "Noto Serif CJK KR"


def font(style, size=None, bold=None):
    style.font.name = FONT; style.element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), FONT)
    if size: style.font.size = Pt(size)
    if bold is not None: style.font.bold = bold


def inline(par, text):
    """**bold**, *italic*, `code`, [text](link) -> runs (links keep their text; the target goes in brackets only for http links)."""
    text = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"\1 (\2)", text); text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)", text):
        if not part: continue
        if part.startswith("**"): r = par.add_run(part[2:-2]); r.bold = True
        elif part.startswith("*"): r = par.add_run(part[1:-1]); r.italic = True
        elif part.startswith("`"): r = par.add_run(part[1:-1]); r.font.name = "Noto Sans Mono CJK KR"; r.font.size = Pt(9)
        else: par.add_run(part)


def table(doc, rows):
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows if not re.match(r"^\|?\s*:?-{2,}", r.strip())]
    n = max(len(r) for r in cells); t = doc.add_table(rows=len(cells), cols=n); t.style = "Table Grid"
    for i, r in enumerate(cells):
        for j in range(n):
            p = t.cell(i, j).paragraphs[0]; inline(p, r[j] if j < len(r) else "")
            for run in p.runs:
                run.font.size = Pt(9)
                if i == 0: run.bold = True
    doc.add_paragraph()


def build(md_path, out):
    lines = Path(md_path).read_text(encoding="utf-8").splitlines(); doc = Document()
    for s in doc.sections: s.page_height, s.page_width = Mm(297), Mm(210); s.left_margin = s.right_margin = Mm(22); s.top_margin = s.bottom_margin = Mm(22)
    font(doc.styles["Normal"], 10.5)
    for name, size in (("Title", 17), ("Heading 1", 13), ("Heading 2", 11.5), ("Heading 3", 10.5)): font(doc.styles[name], size, True)
    for name in ("List Bullet", "List Bullet 2", "List Number"): font(doc.styles[name], 10.5)
    i, first_meta = 0, True
    while i < len(lines):
        line = lines[i]
        if not line.strip(): i += 1; continue
        if line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"): rows.append(lines[i]); i += 1
            table(doc, rows); continue
        if m := re.match(r"^(#{1,3}) (.+)", line):
            lvl = len(m[1])
            if lvl == 1: p = doc.add_paragraph(style="Title"); inline(p, m[2]); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            else: p = doc.add_heading(level=lvl - 1); inline(p, m[2])
        elif first_meta and re.match(r"^\*[^*].*\*$", line.strip()):
            p = doc.add_paragraph(); inline(p, line.strip()); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; first_meta = False
        elif m := re.match(r"^(\s*)[-*] (.+)", line):
            p = doc.add_paragraph(style="List Bullet 2" if len(m[1]) >= 2 else "List Bullet"); inline(p, m[2])
        elif m := re.match(r"^(\s*)\d+\. (.+)", line):
            p = doc.add_paragraph(style="List Number"); inline(p, m[2])
        elif line.startswith(">"):
            p = doc.add_paragraph(); inline(p, line.lstrip("> ")); p.paragraph_format.left_indent = Mm(8)
        else:
            p = doc.add_paragraph(); inline(p, line.strip())
        i += 1
    path = out / (Path(md_path).stem + ".docx"); doc.save(path); return path


if __name__ == "__main__":
    out = Path("output/논문"); out.mkdir(parents=True, exist_ok=True)
    for p in sys.argv[1:] or sorted(Path("papers").glob("[0-9]*.md")):
        print(build(p, out))
