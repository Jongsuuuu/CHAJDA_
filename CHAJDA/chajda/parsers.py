"""형식별 파서

모든 파서는 section 목록을 돌려준다.
section = {"kind": "text"|"table", "text": 본문 또는 표 캡션, "rows": 표 행(2차원 리스트) 또는 None,
           "loc": 위치(p.3, slide 2, sheet '요약' 등), "heading": 소제목, "ocr": OCR 여부, "ocr_low": 저신뢰 글자}

병합 셀 규칙(DOCX·PPTX·XLSX 공통): 세로로 병합된 칸은 아래 행에도 같은 값을 채우고(행 하나만 떼어 봐도
뜻이 통하도록), 가로로 병합된 칸은 첫 칸에만 값을 둔다(같은 값이 'A | A | A'처럼 반복되지 않도록).
"""
import csv
import datetime as _dt
import io
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from .text import normalize

PARSER_VERSION = 4  # 파싱 결과가 달라지는 수정을 하면 올린다(적재 설정 키에 들어가 전체 재처리를 유도)

TEXT_EXT = {".md", ".txt"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp"}
SUPPORTED = {".pdf", ".docx", ".pptx", ".xlsx", ".xlsm", ".csv", ".tsv", ".json", ".jsonl"} | TEXT_EXT | IMAGE_EXT
PDF_TABLE_MODES = ("off", "duplicate", "dedup")


class ParseError(Exception):
    pass


def text_sec(text, loc="", heading="", ocr=False, ocr_low=()):
    return {"kind": "text", "text": (text or "").strip(), "rows": None, "loc": loc, "heading": heading, "ocr": ocr,
            "ocr_low": list(ocr_low)}


def ocr_sec(ocr, image, loc, cfg=None):
    if hasattr(ocr, "read_full"):
        layout = getattr(cfg, "ocr_layout", None)
        r = ocr.read_full(image, layout=layout) if layout else ocr.read_full(image)
        return text_sec(r["text"], loc=loc, ocr=True, ocr_low=[t for t, _ in r.get("low", [])])
    return text_sec(ocr.read(image), loc=loc, ocr=True)


def table_sec(rows, loc="", heading="", caption=""):
    rows = [[normalize(str(c)) if c is not None else "" for c in r] for r in rows]
    rows = [r for r in rows if any(c for c in r)]
    return {"kind": "table", "text": caption, "rows": rows, "loc": loc, "heading": heading, "ocr": False, "ocr_low": []}


def rows_to_markdown(rows):
    if not rows:
        return ""
    w = max(len(r) for r in rows)
    rows = [[str(c).replace("|", "/") for c in r] + [""] * (w - len(r)) for r in rows]
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * w]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(lines)


def read_text_any(path, encodings):
    """BOM(UTF-8·UTF-16)을 먼저 보고, 없으면 encodings 순서대로 시도한다."""
    raw = Path(path).read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16"), "utf-16"
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw[3:].decode("utf-8", errors="replace"), "utf-8-sig"
    for enc in encodings:
        try:
            return raw.decode(enc), enc
        except (UnicodeDecodeError, LookupError):
            continue
    raise ParseError(f"인코딩 판별 실패 (시도: {', '.join(encodings)})")


def _split_header(rows):
    """표 위에 붙은 제목 줄(채워진 칸이 1개 이하)은 캡션으로 떼어 낸다."""
    caption = []
    for idx, r in enumerate(rows):
        filled = [c for c in r if c not in (None, "")]
        if len(filled) >= 2:
            return caption, rows[idx:]
        if filled:
            caption.append(str(filled[0]))
    return caption, []


# ---------- PDF ----------
_MARGIN = 0.07
_PAGE_NO = re.compile(r"^[\s\-–—|·]*(page\s*)?\d{1,4}(\s*(/|of)\s*\d{1,4})?[\s\-–—|·]*$", re.I)
_TRAIL_PAGE_NO = re.compile(r"[|·]\s*\d{1,4}\s*$")
_UNIT = re.compile(r"\(\s*단위\s*[:：]\s*([^)]{1,20})\)")


def _margin(b, height):
    return b[3] <= height * _MARGIN or b[1] >= height * (1 - _MARGIN)


def _boilerplate(pages):
    """여러 페이지의 위·아래 여백에 반복되는 머리말·꼬리말(숫자만 다른 것 포함)"""
    if len(pages) < 2:
        return set()
    seen = Counter()
    for page, blocks in pages:
        keys = {re.sub(r"\d+", "#", b[4].strip()) for b in blocks if _margin(b, page.rect.height)}
        seen.update(keys)
    return {k for k, n in seen.items() if n >= 2 and n >= len(pages) * 0.5}


def _is_boiler(b, height, boiler):
    if not _margin(b, height):
        return False
    t = b[4].strip()
    return re.sub(r"\d+", "#", t) in boiler or bool(_PAGE_NO.match(t)) or bool(_TRAIL_PAGE_NO.search(t) and len(t) <= 60)


def _overlap_ratio(r, t):
    inter = r & t
    if inter.is_empty:
        return 0.0
    return inter.get_area() / max(r.get_area(), 1e-6)


def parse_pdf(path, cfg, ocr=None):
    """PyMuPDF 한 번만 열어 본문 블록·표·스캔 페이지를 처리한다.
    pdf_table_mode: off(표 추출 안 함) / duplicate(본문+표 둘 다, 이전 방식) / dedup(표 영역의 본문 블록은 빼고 표로만)"""
    import pymupdf
    mode = getattr(cfg, "pdf_table_mode", "dedup")
    if mode not in PDF_TABLE_MODES:
        raise ParseError(f"pdf_table_mode는 {PDF_TABLE_MODES} 중 하나여야 합니다: {mode!r}")
    secs = []
    doc = pymupdf.open(path)
    try:
        pages = [(page, [b for b in page.get_text("blocks", sort=True) if b[6] == 0 and b[4].strip()]) for page in doc]
        boiler = _boilerplate(pages)
        for i, (page, blocks) in enumerate(pages):
            loc, height = f"p.{i + 1}", page.rect.height
            blocks = [b for b in blocks if not _is_boiler(b, height, boiler)]
            if sum(len(b[4].strip()) for b in blocks) < cfg.scan_min_chars:
                if cfg.ocr_enabled and ocr is not None:
                    secs.append(ocr_sec(ocr, page.get_pixmap(dpi=200).tobytes("png"), loc, cfg))
                elif blocks:
                    secs.append(text_sec("\n".join(b[4].strip() for b in blocks), loc=loc))
                continue
            tables = []
            if mode != "off":
                try:
                    tables = [t for t in page.find_tables().tables]
                except Exception:
                    tables = []
            kept = []
            for t in tables:
                rows = t.extract()
                if rows and len(rows) >= 2:
                    kept.append((pymupdf.Rect(t.bbox), rows))
            rects = [r for r, _ in kept]  # 실제로 표로 넣는 영역만 본문에서 뺀다(한 행짜리 표의 글자가 사라지지 않도록)
            items = []
            for b in blocks:
                if mode == "dedup" and any(_overlap_ratio(pymupdf.Rect(b[:4]), r) > 0.5 for r in rects):
                    continue
                items.append((b[1], 0, "text", b[4].strip()))
            for r, rows in kept:
                items.append((r.y0, 1, "table", rows))
            items.sort(key=lambda x: (x[0], x[1]))
            unit = _UNIT.search(" ".join(" ".join(b[4].split()) for b in blocks))
            unit = f" (단위: {unit.group(1).strip()})" if unit else ""
            buf = []

            def flush():
                if buf:
                    secs.append(text_sec("\n".join(buf), loc=loc))
                    buf.clear()

            for _, _, kind, payload in items:
                if kind == "text":
                    buf.append(payload)
                    continue
                # 표 바로 위의 한 줄짜리 문장(표 제목·'다음과 같다' 안내문)은 표 캡션으로 붙인다.
                # 따로 두면 '손익계산서'처럼 제목만 있는 조각 청크가 생기고, 표에서는 제목이 사라진다.
                intro = buf.pop() if buf and "\n" not in buf[-1] and len(buf[-1]) <= 120 else ""
                flush()
                cap = intro if (not unit or "단위" in intro) else f"{intro}{unit}".strip()
                secs.append(table_sec(payload, loc=loc, heading=intro if len(intro) <= 40 else "", caption=cap))
            flush()
    finally:
        doc.close()
    return secs


# ---------- DOCX ----------
def _docx_rows(table):
    """병합 셀을 규칙대로 펼친 표 행. 가로 병합(gridSpan)은 첫 칸만, 세로 병합(vMerge continue)은 위 값을 채운다."""
    from docx.table import _Cell
    grid = []
    for tr in table._tbl.tr_lst:
        row = [""] * (getattr(tr, "grid_before", 0) or 0)
        for tc in tr.tc_lst:
            span = tc.grid_span or 1
            col = len(row)
            if tc.vMerge == "continue":
                above = grid[-1][col] if grid and col < len(grid[-1]) else ""
                text = above
            else:
                text = _Cell(tc, table).text
            row.append(text)
            row.extend([""] * (span - 1))
        grid.append(row)
    return grid


def parse_docx(path, cfg, ocr=None):
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph
    d = Document(path)
    secs, buf, heading = [], [], ""

    def flush():
        if buf:
            secs.append(text_sec("\n".join(buf), heading=heading))
            buf.clear()

    for el in d.element.body.iterchildren():
        tag = el.tag.split("}")[-1]
        if tag == "p":
            p = Paragraph(el, d)
            txt = p.text.strip()
            if not txt:
                continue
            style = (p.style.name or "") if p.style is not None else ""
            if style.startswith(("Heading", "Title", "제목")):
                flush()
                heading = txt
            else:
                buf.append(("- " if "List" in style else "") + txt)
        elif tag == "tbl":
            flush()
            rows = _docx_rows(Table(el, d))
            if rows:
                secs.append(table_sec(rows, heading=heading))
    flush()
    return secs


# ---------- PPTX ----------
def _iter_shapes(shapes):
    """그룹 도형 안의 도형까지 재귀로 펼친다. 위치 정렬은 같은 층(그룹 안 좌표계) 안에서만 한다."""
    from pptx.shapes.group import GroupShape
    for sh in sorted(shapes, key=lambda s: ((s.top or 0), (s.left or 0))):
        if isinstance(sh, GroupShape):
            yield from _iter_shapes(sh.shapes)
        else:
            yield sh


def _pptx_rows(tbl):
    n_rows, n_cols = len(tbl.rows), len(tbl.columns)
    grid = [[None] * n_cols for _ in range(n_rows)]
    for r in range(n_rows):
        for c in range(n_cols):
            cell = tbl.cell(r, c)
            if cell.is_merge_origin:
                text = cell.text
                for dr in range(cell.span_height):
                    for dc in range(cell.span_width):
                        if r + dr < n_rows and c + dc < n_cols:
                            grid[r + dr][c + dc] = text if dc == 0 else ""
            elif grid[r][c] is None:
                grid[r][c] = "" if cell.is_spanned else cell.text
    return [[x or "" for x in row] for row in grid]


def _chart_rows(chart):
    plot = chart.plots[0]
    cats = [str(c) for c in plot.categories]
    series = list(plot.series)
    rows = [["항목"] + [s.name or f"계열{i + 1}" for i, s in enumerate(series)]]
    for j, cat in enumerate(cats):
        rows.append([cat] + [("" if j >= len(s.values) or s.values[j] is None else _num_str(s.values[j])) for s in series])
    title = chart.chart_title.text_frame.text if chart.has_title and chart.chart_title.has_text_frame else ""
    return rows, title


def parse_pptx(path, cfg, ocr=None):
    from pptx import Presentation
    secs = []
    for i, slide in enumerate(Presentation(path).slides, 1):
        loc = f"slide {i}"
        title_shape = slide.shapes.title
        title = title_shape.text.strip() if title_shape is not None and title_shape.has_text_frame else ""
        title_id = title_shape.shape_id if title_shape is not None else None
        shapes = list(_iter_shapes(slide.shapes))
        lines, tables = [], []
        for sh in shapes:
            if sh.shape_id == title_id:
                continue
            if getattr(sh, "has_text_frame", False) and sh.has_text_frame:
                lines += [p.text for p in sh.text_frame.paragraphs if p.text.strip()]
            if getattr(sh, "has_table", False) and sh.has_table:
                tables.append(table_sec(_pptx_rows(sh.table), loc=loc, heading=title))
            if getattr(sh, "has_chart", False) and sh.has_chart:
                try:
                    rows, ctitle = _chart_rows(sh.chart)
                    tables.append(table_sec(rows, loc=loc, heading=title, caption=f"[차트] {ctitle}".strip()))
                except Exception:
                    pass
        if slide.has_notes_slide:
            note = slide.notes_slide.notes_text_frame.text.strip()
            if note:
                lines.append(f"(발표자 노트) {note}")
        if title or lines:
            secs.append(text_sec("\n".join([title] + lines), loc=loc, heading=title))
        secs += tables
    return secs


# ---------- XLSX ----------
def _num_str(v):
    if isinstance(v, float):
        return str(int(v)) if v.is_integer() else f"{round(v, 6):g}"
    return str(v)


def _cell_str(v, number_format=""):
    if v is None:
        return ""
    if isinstance(v, bool):
        return "TRUE" if v else "FALSE"
    if isinstance(v, _dt.datetime):
        return v.strftime("%Y-%m-%d") if (v.hour, v.minute, v.second) == (0, 0, 0) else v.strftime("%Y-%m-%d %H:%M")
    if isinstance(v, _dt.date):
        return v.strftime("%Y-%m-%d")
    if isinstance(v, (int, float)) and "%" in (number_format or ""):
        return f"{round(v * 100, 4):g}%"
    return _num_str(v)


def parse_xlsx(path, cfg, ocr=None):
    """수식 원문·병합 범위를 보려고 일반 모드로 연다. 계산값이 없는 수식 셀은 작은 평가기로 계산하고,
    계산할 수 없으면 수식 원문(=...)을 그대로 보여 준다."""
    from openpyxl import load_workbook

    from .xlformula import FormulaError, WorkbookEvaluator, _formula_text, _is_formula
    wb = load_workbook(path, data_only=False)
    has_formula = any(_is_formula(c.value) for ws in wb.worksheets for row in ws.iter_rows() for c in row)
    wbv = load_workbook(path, data_only=True) if has_formula else None
    ev = WorkbookEvaluator(wb, wbv) if has_formula else None
    max_rows = getattr(cfg, "xlsx_max_rows", 20000)
    secs = []
    for ws in wb.worksheets:
        n_rows = min(ws.max_row or 0, max_rows)
        n_cols = ws.max_column or 0
        if not n_rows or not n_cols:
            continue
        grid = []
        for cells in ws.iter_rows(min_row=1, max_row=n_rows, max_col=n_cols):  # ws.cell()과 달리 빈 셀을 새로 만들지 않음
            row = []
            for cell in cells:
                v = cell.value
                if _is_formula(v):
                    cached = wbv[ws.title][cell.coordinate].value if wbv is not None else None
                    if cached is None:
                        try:
                            cached = ev.evaluate(_formula_text(v), ws.title)
                        except (FormulaError, RecursionError, ValueError, TypeError, OverflowError, ZeroDivisionError):
                            cached = _formula_text(v)
                    v = cached
                row.append(_cell_str(v, getattr(cell, "number_format", "")))
            row += [""] * (n_cols - len(row))
            grid.append(row)
        for rng in ws.merged_cells.ranges:  # 세로 병합은 아래로 채우고, 가로 병합은 첫 칸만
            top = rng.min_row - 1
            if top >= len(grid):
                continue
            val = grid[top][rng.min_col - 1]
            for r in range(rng.min_row, min(rng.max_row, n_rows) + 1):
                for c in range(rng.min_col, rng.max_col + 1):
                    grid[r - 1][c - 1] = val if c == rng.min_col else ""
        caption, table = _split_header(grid)
        if not table:  # 한 열짜리 시트: 모든 행이 캡션으로 빠지지 않도록 그대로 표로 둔다
            caption, table = [], [r for r in grid if any(r)]
        if table:
            note = f" (앞 {max_rows}행만 적재)" if (ws.max_row or 0) > max_rows else ""
            secs.append(table_sec(table, loc=f"sheet '{ws.title}'", heading=ws.title, caption=" / ".join(caption) + note))
    wb.close()
    if wbv is not None:
        wbv.close()
    return secs


# ---------- CSV ----------
_DELIMS = (",", ";", "\t", "|")


def sniff_delimiter(text, ext=".csv"):
    """앞 50줄에서 열 개수가 가장 일정하게 나오는 구분자를 고른다(쉼표·세미콜론·탭·세로선)."""
    lines = [ln for ln in text.splitlines() if ln.strip()][:50]
    if not lines:
        return "\t" if ext == ".tsv" else ","
    best, best_score = ("\t" if ext == ".tsv" else ","), None
    for d in _DELIMS:
        lens = [len(r) for r in csv.reader(io.StringIO("\n".join(lines)), delimiter=d) if r]
        if not lens:
            continue
        mode, freq = Counter(lens).most_common(1)[0]
        score = (mode > 1, freq / len(lens), mode)
        if best_score is None or score > best_score:
            best, best_score = d, score
    return best


def parse_csv(path, cfg, ocr=None):
    text, _ = read_text_any(path, cfg.csv_encodings)
    delim = sniff_delimiter(text, Path(path).suffix.lower())
    rows = [r for r in csv.reader(io.StringIO(text), delimiter=delim)]
    caption, table = _split_header(rows)
    if not table:  # 한 열짜리 파일: 모든 행이 캡션으로도, 표로도 들어가 내용이 두 번 적재되지 않도록(XLSX와 같은 규칙)
        caption, table = [], rows
    return [table_sec(table, loc="", caption=" / ".join(caption))]


# ---------- JSON ----------
def _flatten(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _flatten(v, f"{prefix}.{k}" if prefix else k)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _flatten(v, f"{prefix}[{i}]")
    else:
        yield prefix, obj


def _records(items, key):
    return [text_sec("\n".join(f"{p}: {val}" for p, val in _flatten(it)), loc=f"{key}[{i}]", heading=key)
            for i, it in enumerate(items)]


def parse_json(path, cfg, ocr=None):
    text, _ = read_text_any(path, cfg.csv_encodings)
    if Path(path).suffix.lower() == ".jsonl":
        items = [json.loads(ln) for ln in text.splitlines() if ln.strip()]
        return _records(items, "records") if items else []
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise ParseError(f"JSON 형식 오류: {e}") from e
    secs, head = [], []
    if isinstance(data, dict):
        for k, v in data.items():
            if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
                secs += _records(v, k)
            else:
                head += [f"{p}: {val}" for p, val in _flatten(v, k)]
    elif isinstance(data, list) and data and all(isinstance(x, dict) for x in data):
        secs = _records(data, "items")
    else:
        head = [f"{p}: {val}" for p, val in _flatten(data)]
    if head:
        secs.insert(0, text_sec("\n".join(head), loc="root"))
    return secs


# ---------- Markdown / TXT ----------
def parse_markdown(path, cfg, ocr=None):
    text, _ = read_text_any(path, cfg.csv_encodings)
    secs, heading, buf = [], "", []
    for line in text.splitlines():
        m = re.match(r"^(#{1,6})\s+(.*)", line)
        if m:
            if "".join(buf).strip():
                secs.append(text_sec("\n".join(buf), heading=heading))
            heading, buf = m.group(2).strip(), []
        else:
            buf.append(line)
    if "".join(buf).strip():
        secs.append(text_sec("\n".join(buf), heading=heading))
    return secs


def parse_txt(path, cfg, ocr=None):
    text, _ = read_text_any(path, cfg.csv_encodings)
    return [text_sec(text)]


# ---------- 이미지 ----------
def parse_image(path, cfg, ocr=None):
    if not cfg.ocr_enabled or ocr is None:
        return []
    return [ocr_sec(ocr, Path(path).read_bytes(), "image", cfg)]


PARSERS = {".pdf": parse_pdf, ".docx": parse_docx, ".pptx": parse_pptx, ".xlsx": parse_xlsx, ".xlsm": parse_xlsx,
           ".csv": parse_csv, ".tsv": parse_csv, ".json": parse_json, ".jsonl": parse_json,
           ".md": parse_markdown, ".txt": parse_txt}
PARSERS.update({e: parse_image for e in IMAGE_EXT})


_DATE = r"(\d{4})\s*[-./년]\s*(\d{1,2})\s*[-./월]\s*(\d{1,2})\s*일?"
_EFFECTIVE = re.compile(r"(시행\s*일자?|적용\s*일자?|효력\s*발생일)\s*[:：]?\s*" + _DATE)


def effective_date(text):
    for m in _EFFECTIVE.finditer(text or ""):
        y, mo, d = int(m.group(2)), int(m.group(3)), int(m.group(4))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d}"
    return ""


def doc_meta(sections, file_name):
    file_name = unicodedata.normalize("NFC", file_name)
    head = " ".join(s["text"] for s in sections[:3])[:3000]
    meta = {}
    date = effective_date(head)
    if date:
        meta["effective_date"] = date
    m = re.search(r"(?<![A-Za-z])v(\d+\.\d+)(?!\.?\d)", file_name) or re.search(r"버전\s*[:：]?\s*v?(\d+\.\d+)(?!\.?\d)", head)
    if m:
        meta["version"] = "v" + m.group(1)
    first_line = (sections[0]["text"] if sections else "").strip().split("\n")[0]
    meta["draft"] = "초안" in file_name or "초안" in first_line
    meta["family"] = family_key(file_name)
    return meta


def family_key(file_name):
    stem = unicodedata.normalize("NFC", Path(file_name).stem)
    stem = re.sub(r"_?초안(\([^)]*\))?", "", stem)
    stem = re.sub(r"_?v\d+(\.\d+)*$", "", stem)
    return stem.strip("_ ")


def parse_file(path, cfg, ocr=None):
    ext = Path(path).suffix.lower()
    if ext not in PARSERS:
        raise ParseError(f"지원하지 않는 형식: {ext}")
    secs = [s for s in PARSERS[ext](str(path), cfg, ocr) if s["text"] or s["rows"]]
    return secs, doc_meta(secs, Path(path).name)
