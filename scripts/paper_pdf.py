"""Turn the exported Word file into a review copy: Korean line breaking, wider narrow columns, page-bottom footnotes.

Usage: paper_pdf.py EXPORTED.docx OUT_DIR   (writes 논문_검토용.docx and, through LibreOffice, 논문_검토용.pdf)
"""
import re, subprocess, sys, tempfile, zipfile
from pathlib import Path

FONT = "Noto Serif CJK KR"


def widen(xml):
    """Set the column widths of the two tables whose model names were split."""
    plans = {"본문에 맞는 점수": [19, 17, 46, 18], "다섯 회사 평균": [17, 23, 12, 12, 10, 12, 14], "작품 평균 CER": [20, 40, 40]}
    def one(m):
        t = m[0]
        for key, share in plans.items():
            if key in "".join(re.findall(r"<w:t[^>]*>([^<]*)", t)):
                old = [int(x) for x in re.findall(r'<w:gridCol w:w="(\d+)"', t)]
                assert len(old) == len(share), (key, old)
                total = sum(old); new = [total * s // sum(share) for s in share]
                it = iter(new); t = re.sub(r'<w:gridCol w:w="\d+"', lambda _: f'<w:gridCol w:w="{next(it)}"', t)
                def row(r):
                    i = iter(new); return re.sub(r'<w:tcW w:w="\d+"', lambda _: f'<w:tcW w:w="{next(i)}"', r[0])
                t = re.sub(r"<w:tr[ >].*?</w:tr>", row, t, flags=re.S)
                t = re.sub(r'<w:tblW [^>]*/>', f'<w:tblW w:w="{total}" w:type="dxa"/>', t)
        return t
    return re.sub(r"<w:tbl>.*?</w:tbl>", one, xml, flags=re.S)


def small(table):
    """Nine-point text in tables, so that model names are not split."""
    size = '<w:sz w:val="18"/><w:szCs w:val="18"/>'
    table = re.sub(r"<w:r>(?=<w:t[ >])", f"<w:r><w:rPr>{size}</w:rPr>", table)
    return re.sub(r"<w:r><w:rPr>(?!<w:sz )((?:(?!<w:sz |</w:rPr>).)*)</w:rPr>(?=<w:t[ >])", rf"<w:r><w:rPr>\1{size}</w:rPr>", table)


def tidy(src, dst):
    """Settings LibreOffice ignores in Word files: no gap between digits and Hangul, no opening quote at a line end."""
    item = '<config:config-item config:name="{}" config:type="string">{}</config:config-item>'
    rules = {"Language": "ko", "Country": "KR", "Variant": "", "BeginLine": "!%),.:;?]}’”、。〉》」』】〕！％），．：；？］｝…", "EndLine": "([{‘“〈《「『【〔（［｛"}
    entry = "<config:config-item-map-entry>" + "".join(item.format(k, v) for k, v in rules.items()) + "</config:config-item-map-entry>"
    block = f'<config:config-item-map-indexed config:name="ForbiddenCharacters">{entry}</config:config-item-map-indexed>'
    with zipfile.ZipFile(src) as a, zipfile.ZipFile(dst, "w") as b:
        for i in a.infolist():
            d = a.read(i.filename)
            if i.filename in ("styles.xml", "content.xml"):
                d = d.decode().replace('text-autospace="ideograph-alpha"', 'text-autospace="none"').encode()
            if i.filename == "settings.xml":
                t = re.sub(r'<config:config-item-map-indexed config:name="ForbiddenCharacters">.*?</config:config-item-map-indexed>', "", d.decode(), flags=re.S)
                d = re.sub(r'(<config:config-item-set config:name="ooo:configuration-settings">)', lambda m: m[1] + block, t).encode()
            b.writestr(i, d, compress_type=i.compress_type)


def convert(path, kind, out):
    subprocess.run(["soffice", f"-env:UserInstallation=file://{out}/profile", "--headless", "--convert-to", kind, "--outdir", str(out), str(path)], check=True, capture_output=True)


def rewrite(src, dst, font=None):
    with zipfile.ZipFile(src) as a, zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as b:
        for n in a.namelist():
            d = a.read(n)
            if n == "word/document.xml":
                t = widen(d.decode()).replace("Dec 16, 2026", "2026년 12월 16일")
                t = re.sub(r"<w:tbl>.*?</w:tbl>", lambda m: small(m[0]), t, flags=re.S)
                t = t.replace("<w:trPr><w:tblHeader/></w:trPr>", "<w:trPr><w:cantSplit/><w:tblHeader/></w:trPr>")
                t = re.sub(r"<w:tr>(?=<w:tc>)", "<w:tr><w:trPr><w:cantSplit/></w:trPr>", t)
                d = t.encode()
            if n == "word/styles.xml":
                t = d.decode()
                t = t.replace('<w:lang w:val="en-US"/>', '<w:lang w:val="en-US" w:eastAsia="ko-KR"/>', 1)
                t = t.replace('<w:name w:val="Normal"/><w:qFormat/>', '<w:name w:val="Normal"/><w:qFormat/><w:pPr><w:autoSpaceDE w:val="0"/><w:autoSpaceDN w:val="0"/></w:pPr>')
                t = re.sub(r"(<w:pPr>(?:<w:(?:keepNext|keepLines|pageBreakBefore|numPr|pBdr|shd|tabs)\b[^>]*/>)*)", r'\1<w:autoSpaceDE w:val="0"/><w:autoSpaceDN w:val="0"/>', t)
                if font:
                    t = re.sub(r"<w:rFonts[^>]*/>", '<w:rFonts w:ascii="{0}" w:hAnsi="{0}" w:eastAsia="{0}" w:cs="{0}"/>'.format(font), t)
                d = t.encode()
            b.writestr(n, d)


if __name__ == "__main__":
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        rewrite(src, tmp / "raw.docx", FONT)
        convert(tmp / "raw.docx", "odt", tmp)
        tidy(tmp / "raw.odt", tmp / "paper.odt")
        convert(tmp / "paper.odt", "pdf", tmp)
        (out / "논문_검토용.pdf").write_bytes((tmp / "paper.pdf").read_bytes())
    rewrite(src, out / "논문_검토용.docx")
