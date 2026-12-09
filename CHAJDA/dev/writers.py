"""형식별 문서 작성"""
import os
from pathlib import Path

FONT_DIR = Path(os.environ.get("CHAJDA_FONT_DIR", Path(__file__).resolve().parent / "fonts"))
FONT_R = str(FONT_DIR / "NanumGothic-Regular.ttf")
FONT_B = str(FONT_DIR / "NanumGothic-Bold.ttf")

# ---------- PDF ----------
GLYPH_FIX = str.maketrans({"①": "(1)", "②": "(2)", "③": "(3)", "④": "(4)", "℃": "°C"})
def write_pdf(path, title, blocks, footer=None):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                    TableStyle, PageBreak)
    if "Nanum" not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont("Nanum", FONT_R))
        pdfmetrics.registerFont(TTFont("NanumB", FONT_B))
    fix = lambda s: str(s).translate(GLYPH_FIX)
    st_t = ParagraphStyle("t", fontName="NanumB", fontSize=17, leading=24, spaceAfter=10)
    st_h = ParagraphStyle("h", fontName="NanumB", fontSize=12.5, leading=18, spaceBefore=8, spaceAfter=4)
    st_p = ParagraphStyle("p", fontName="Nanum", fontSize=10, leading=15.5, wordWrap="CJK", spaceAfter=4)
    st_c = ParagraphStyle("c", fontName="Nanum", fontSize=9, leading=12, wordWrap="CJK")
    story = [Paragraph(fix(title), st_t)]
    for b in blocks:
        kind = b[0]
        if kind == "h":
            story.append(Paragraph(fix(b[1]), st_h))
        elif kind == "p":
            story.append(Paragraph(fix(b[1]), st_p))
        elif kind == "table":
            rows = [[Paragraph(fix(c), st_c) for c in r] for r in b[1]]
            widths = b[2] if len(b) > 2 else None
            t = Table(rows, colWidths=[w * mm for w in widths] if widths else None, repeatRows=1)
            t.setStyle(TableStyle([
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EEF5")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]))
            story += [t, Spacer(1, 6)]
        elif kind == "break":
            story.append(PageBreak())
        elif kind == "space":
            story.append(Spacer(1, b[1]))

    def _footer(canvas, doc):
        if footer:
            canvas.setFont("Nanum", 8)
            canvas.drawString(20 * mm, 10 * mm, f"{footer}  |  {doc.page}")

    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm,
                            topMargin=18 * mm, bottomMargin=18 * mm, title=title)
    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)


def write_image_pdf(path, images):
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    c = canvas.Canvas(str(path), pagesize=A4)
    w, h = A4
    for img in images:
        c.drawImage(str(img), 0, 0, width=w, height=h)
        c.showPage()
    c.save()

# ---------- DOCX ----------
def write_docx(path, title, blocks):
    from docx import Document
    d = Document()
    d.add_heading(title, level=0)
    for b in blocks:
        kind = b[0]
        if kind == "h":
            d.add_heading(b[1], level=b[2] if len(b) > 2 else 1)
        elif kind == "p":
            d.add_paragraph(b[1])
        elif kind == "li":
            d.add_paragraph(b[1], style="List Bullet")
        elif kind == "table":
            rows = b[1]
            t = d.add_table(rows=len(rows), cols=len(rows[0]))
            t.style = "Table Grid"
            for i, r in enumerate(rows):
                for j, v in enumerate(r):
                    t.cell(i, j).text = str(v)
    d.save(str(path))

# ---------- PPTX ----------
def write_pptx(path, slides):
    from pptx import Presentation
    from pptx.util import Inches, Pt
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    for s in slides:
        if s.get("table"):
            slide = prs.slides.add_slide(prs.slide_layouts[5])
            slide.shapes.title.text = s["title"]
            rows = s["table"]
            shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(0.7), Inches(1.6),
                                           Inches(11.9), Inches(0.45) * len(rows))
            for i, r in enumerate(rows):
                for j, v in enumerate(r):
                    cell = shape.table.cell(i, j)
                    cell.text = str(v)
                    cell.text_frame.paragraphs[0].font.size = Pt(14)
        else:
            slide = prs.slides.add_slide(prs.slide_layouts[1])
            slide.shapes.title.text = s["title"]
            body = slide.placeholders[1].text_frame
            body.text = s["bullets"][0]
            for line in s["bullets"][1:]:
                body.add_paragraph().text = line
        if s.get("notes"):
            slide.notes_slide.notes_text_frame.text = s["notes"]
    prs.save(str(path))

# ---------- XLSX ----------
def write_xlsx(path, sheets):
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill
    wb = Workbook()
    wb.remove(wb.active)
    for name, titles, header, rows in sheets:
        ws = wb.create_sheet(name)
        r = 1
        for t in titles:
            ws.cell(row=r, column=1, value=t).font = Font(bold=True)
            r += 1
        if titles:
            r += 1
        for j, h in enumerate(header, 1):
            c = ws.cell(row=r, column=j, value=h)
            c.font = Font(bold=True)
            c.fill = PatternFill("solid", fgColor="DDE7F0")
        for row in rows:
            r += 1
            for j, v in enumerate(row, 1):
                ws.cell(row=r, column=j, value=v)
        for j in range(1, len(header) + 1):
            ws.column_dimensions[chr(64 + j)].width = 16
    wb.save(str(path))

# ---------- 이미지 ----------
def _font(size, bold=False):
    from PIL import ImageFont
    return ImageFont.truetype(FONT_B if bold else FONT_R, size)


def degrade(img, seed=0, angle=0.6, noise=10):
    import random
    from PIL import Image, ImageFilter
    rnd = random.Random(seed)
    img = img.convert("L").rotate(angle, expand=False, fillcolor=255, resample=Image.BICUBIC)
    px = img.load()
    w, h = img.size
    for _ in range(int(w * h * 0.004)):
        x, y = rnd.randrange(w), rnd.randrange(h)
        px[x, y] = max(0, min(255, px[x, y] + rnd.randint(-noise * 8, noise * 8)))
    return img.filter(ImageFilter.GaussianBlur(0.45))


def render_text_page(lines, size=(1240, 1754), margin=90, title=None):
    from PIL import Image, ImageDraw
    img = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(img)
    y = margin
    if title:
        f = _font(40, True)
        tw = d.textlength(title, font=f)
        d.text(((size[0] - tw) / 2, y), title, fill="black", font=f)
        y += 90
    f = _font(25)
    for line in lines:
        if line == "":
            y += 22
            continue
        d.text((margin, y), line, fill="black", font=f)
        y += 40
    return img


def render_receipt(r):
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (620, 1000), "white")
    d = ImageDraw.Draw(img)
    f_t, f, f_b = _font(34, True), _font(24), _font(28, True)
    y = 40
    d.text((150, y), "신용카드 매출전표", font=f_t, fill="black"); y += 80
    rows = [("가맹점", r["store"]), ("거래일시", r["date"] + " " + r.get("time", "19:42")),
            ("카드번호", "****-****-****-" + r["card"][-4:]), ("승인번호", r.get("approval", "30418827")),
            ("할부", "일시불")]
    for k, v in rows:
        d.text((40, y), f"{k} : {v}", font=f, fill="black"); y += 48
    d.line((30, y, 590, y), fill="black", width=2); y += 25
    for k, v in r.get("items", []):
        d.text((40, y), k, font=f, fill="black")
        d.text((420, y), f"{v:,}원", font=f, fill="black"); y += 44
    d.line((30, y, 590, y), fill="black", width=2); y += 25
    supply = round(r["amount"] / 1.1)
    for k, v in (("공급가액", supply), ("부가세", r["amount"] - supply)):
        d.text((40, y), k, font=f, fill="black")
        d.text((420, y), f"{v:,}원", font=f, fill="black"); y += 44
    d.text((40, y), "합계금액", font=f_b, fill="black")
    d.text((380, y), f"{r['amount']:,}원", font=f_b, fill="black"); y += 70
    d.text((40, y), "사업자번호 " + r.get("biz", "120-81-55821"), font=f, fill="black")
    return img


def render_orgchart(company, ceo, org):
    from PIL import Image, ImageDraw
    W, H = 1800, 1000
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f_t, f_h, f = _font(40, True), _font(26, True), _font(22)

    def box(cx, cy, text, sub, w=330, h=86, font=f_h):
        d.rectangle((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), outline="black", width=3)
        tw = d.textlength(text, font=font)
        d.text((cx - tw / 2, cy - 34), text, font=font, fill="black")
        sw = d.textlength(sub, font=f)
        d.text((cx - sw / 2, cy + 4), sub, font=f, fill="black")

    title = f"{company} 조직도 (2025.12.31 기준)"
    d.text(((W - d.textlength(title, font=f_t)) / 2, 30), title, font=f_t, fill="black")
    box(W / 2, 150, "대표이사", ceo)
    xs = [W * (i + 0.5) / len(org) for i in range(len(org))]
    d.line((xs[0], 235, xs[-1], 235), fill="black", width=3)
    d.line((W / 2, 193, W / 2, 235), fill="black", width=3)
    for x, (div, (head, teams)) in zip(xs, org.items()):
        d.line((x, 235, x, 290), fill="black", width=3)
        box(x, 333, div, f"본부장 {head}" if div != "기술연구소" else f"소장 {head}", w=380)
        y, prev_bottom = 470, 376
        for team, lead, n in teams:
            d.line((x, prev_bottom, x, y - 43), fill="black", width=2)
            prev_bottom = y + 43
            box(x, y, team, f"팀장 {lead} · {n}명", w=360, font=_font(24, True))
            y += 140
    return img
