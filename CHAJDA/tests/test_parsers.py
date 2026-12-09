"""파서·OCR 조립 회귀 테스트 (합성 파일로 빈틈을 재현)"""
import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chajda.config import Config  # noqa: E402
from chajda.layout import assemble, assemble_naive  # noqa: E402
from chajda.parsers import parse_file, sniff_delimiter  # noqa: E402
from chajda.xlformula import FormulaError, WorkbookEvaluator  # noqa: E402


@pytest.fixture
def cfg(tmp_path):
    return Config(root=tmp_path, data_dir=tmp_path / "data")


def _all_text(secs):
    out = []
    for s in secs:
        out.append(s["text"])
        for r in s["rows"] or []:
            out.append(" | ".join(r))
    return "\n".join(out)


# ---------- JSON ----------
def test_json_bom_and_cp949(tmp_path, cfg):
    obj = {"회사": "세온테크", "projects": [{"id": "PRJ-1", "이름": "스마트팩토리"}]}
    p1 = tmp_path / "bom.json"
    p1.write_bytes(b"\xef\xbb\xbf" + json.dumps(obj, ensure_ascii=False).encode("utf-8"))
    p2 = tmp_path / "cp949.json"
    p2.write_bytes(json.dumps(obj, ensure_ascii=False).encode("cp949"))
    for p in (p1, p2):
        secs, _ = parse_file(p, cfg)
        text = _all_text(secs)
        assert "세온테크" in text and "스마트팩토리" in text


def test_json_top_level_list_and_jsonl(tmp_path, cfg):
    p = tmp_path / "list.json"
    p.write_text(json.dumps([{"a": 1}, {"a": 2}]), encoding="utf-8")
    secs, _ = parse_file(p, cfg)
    assert [s["loc"] for s in secs] == ["items[0]", "items[1]"]
    q = tmp_path / "rec.jsonl"
    q.write_text('{"k": "가"}\n\n{"k": "나"}\n', encoding="utf-8")
    secs, _ = parse_file(q, cfg)
    assert len(secs) == 2 and "나" in secs[1]["text"]


def test_utf16_text(tmp_path, cfg):
    p = tmp_path / "u16.txt"
    p.write_bytes("원격근무 규정".encode("utf-16"))
    secs, _ = parse_file(p, cfg)
    assert secs[0]["text"] == "원격근무 규정"


# ---------- XLSX ----------
def _xlsx(path, build):
    from openpyxl import Workbook
    wb = Workbook()
    build(wb)
    wb.save(path)  # openpyxl은 수식 계산값을 저장하지 않는다 → data_only로 읽으면 None
    return path


def test_xlsx_formula_without_cached_value(tmp_path, cfg):
    def build(wb):
        ws = wb.active
        ws.title = "요약"
        ws.append(["부서", "상반기", "하반기", "합계", "비고"])
        ws.append(["재무팀", 100, 250, "=SUM(B2:C2)", '=IF(D2>300,"초과","정상")'])
        ws.append(["인사팀", 80, 70, "=B3+C3", "=ROUND(D3/3,1)"])
        ws.append(["전체", "=SUM(B2:B3)", "=SUM(C2:C3)", "=SUM(D2:D3)", "=XLOOKUP(1,B2:B3,C2:C3)"])
        ws2 = wb.create_sheet("참조")
        ws2.append(["총합", "=요약!D4*2"])
        ws2.append(["가중", "='요약'!B2*10%"])
    secs, _ = parse_file(_xlsx(tmp_path / "f.xlsx", build), cfg)
    rows = {s["loc"]: s["rows"] for s in secs}
    summ = rows["sheet '요약'"]
    assert summ[1] == ["재무팀", "100", "250", "350", "초과"]
    assert summ[2] == ["인사팀", "80", "70", "150", "50"]
    assert summ[3][:4] == ["전체", "180", "320", "500"]
    assert summ[3][4].startswith("=XLOOKUP")  # 지원하지 않는 함수는 수식 원문을 보여 준다
    ref = rows["sheet '참조'"]
    assert ref[0] == ["총합", "1000"] and ref[1] == ["가중", "10"]


def test_xlsx_formula_cycle_is_error():
    from openpyxl import Workbook
    wb = Workbook()
    ws = wb.active
    ws["A1"], ws["A2"] = "=A2+1", "=A1+1"
    with pytest.raises(FormulaError):
        WorkbookEvaluator(wb).cell(ws.title, "A1")


def test_xlsx_merged_cells(tmp_path, cfg):
    def build(wb):
        ws = wb.active
        ws.title = "예산"
        ws["A1"] = "2026 부서별 예산"
        ws.merge_cells("A1:C1")                      # 가로 병합 제목 → 캡션
        ws.append(["본부", "팀", "예산"])
        ws.append(["경영지원", "재무팀", 10])
        ws.append([None, "인사팀", 20])
        ws.merge_cells("A3:A4")                      # 세로 병합 → 아래 행에도 채움
        ws.append(["합계", None, 30])
        ws.merge_cells("A5:B5")                      # 가로 병합 → 첫 칸에만
    secs, _ = parse_file(_xlsx(tmp_path / "m.xlsx", build), cfg)
    s = secs[0]
    assert s["text"] == "2026 부서별 예산"
    assert s["rows"] == [["본부", "팀", "예산"], ["경영지원", "재무팀", "10"], ["경영지원", "인사팀", "20"],
                         ["합계", "", "30"]]


def test_xlsx_dates_and_percent(tmp_path, cfg):
    import datetime as dt

    def build(wb):
        ws = wb.active
        ws.append(["일자", "비중"])
        ws.append([dt.datetime(2025, 11, 3), 0.442])
        ws["B2"].number_format = "0.0%"
    secs, _ = parse_file(_xlsx(tmp_path / "d.xlsx", build), cfg)
    assert secs[0]["rows"][1] == ["2025-11-03", "44.2%"]


# ---------- PPTX ----------
def test_pptx_group_shapes_merged_table_and_chart(tmp_path, cfg):
    from pptx import Presentation
    from pptx.chart.data import CategoryChartData
    from pptx.enum.chart import XL_CHART_TYPE
    from pptx.util import Inches
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    slide.shapes.title.text = "조직 현황"
    grp = slide.shapes.add_group_shape()
    box = grp.shapes.add_textbox(Inches(1), Inches(2), Inches(3), Inches(1))
    box.text_frame.text = "그룹 안의 글자: 품질보증팀 12명"
    inner = grp.shapes.add_group_shape()
    inner.shapes.add_textbox(Inches(1), Inches(3), Inches(3), Inches(1)).text_frame.text = "중첩 그룹 글자"
    tbl = slide.shapes.add_table(3, 3, Inches(5), Inches(2), Inches(4), Inches(1.5)).table
    for r in range(3):
        for c in range(3):
            tbl.cell(r, c).text = f"r{r}c{c}"
    tbl.cell(1, 0).merge(tbl.cell(2, 0))   # 세로 병합
    tbl.cell(0, 1).merge(tbl.cell(0, 2))   # 가로 병합
    cd = CategoryChartData()
    cd.categories = ["1분기", "2분기"]
    cd.add_series("매출", (10.0, 12.5))
    slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(1), Inches(4), Inches(4), Inches(2), cd)
    p = tmp_path / "g.pptx"
    prs.save(p)
    secs, _ = parse_file(p, cfg)
    text = _all_text(secs)
    assert "품질보증팀 12명" in text and "중첩 그룹 글자" in text
    table = next(s for s in secs if s["kind"] == "table" and s["rows"][0][0] == "r0c0")
    assert table["rows"][0] == ["r0c0", "r0c1 r0c2", ""]   # python-pptx는 병합 시 글자를 원점 칸으로 모은다
    assert table["rows"][1][0] == table["rows"][2][0] == "r1c0 r2c0"
    chart = next(s for s in secs if s["text"].startswith("[차트]"))
    assert chart["rows"] == [["항목", "매출"], ["1분기", "10"], ["2분기", "12.5"]]


# ---------- DOCX ----------
def test_docx_merged_cells(tmp_path, cfg):
    from docx import Document
    d = Document()
    t = d.add_table(rows=3, cols=3)
    for i, r in enumerate(t.rows):
        for j, c in enumerate(r.cells):
            c.text = f"{i}{j}"
    t.cell(0, 0).merge(t.cell(0, 1))
    t.cell(1, 2).merge(t.cell(2, 2))
    p = tmp_path / "m.docx"
    d.save(p)
    secs, _ = parse_file(p, cfg)
    rows = secs[0]["rows"]
    assert rows[0] == ["00 01", "", "02"]          # 가로 병합: 첫 칸만
    assert rows[2] == ["20", "21", "12 22"]       # 세로 병합: 아래 행에도 채움


# ---------- CSV ----------
@pytest.mark.parametrize("delim,enc", [(";", "utf-8"), (";", "cp949"), ("\t", "utf-8"), (",", "utf-8-sig"), ("|", "utf-8")])
def test_csv_delimiters(tmp_path, cfg, delim, enc):
    rows = [["거래처", "금액", "메모"], ["대한정밀", "1,872,000", "단가 156,000"], ["한빛", "12,500", "A; B"]]
    p = tmp_path / "t.csv"
    with open(p, "w", encoding=enc, newline="") as f:
        csv.writer(f, delimiter=delim).writerows(rows)
    secs, _ = parse_file(p, cfg)
    assert secs[0]["rows"] == rows


def test_sniff_prefers_consistent_columns():
    assert sniff_delimiter("a;b;c\n1,5;2;3\n4;5,5;6\n") == ";"
    assert sniff_delimiter("a,b\n1,2\n") == ","


# ---------- PDF ----------
PDF = ROOT / "data" / "재무" / "2025_재무제표.pdf"


@pytest.mark.skipif(not PDF.exists(), reason="데이터 없음")
@pytest.mark.parametrize("mode,expected", [("off", 1), ("duplicate", 2), ("dedup", 1)])
def test_pdf_table_not_duplicated(tmp_path, mode, expected):
    c = Config(root=tmp_path, pdf_table_mode=mode, ocr_enabled=False)
    secs, _ = parse_file(PDF, c)
    text = _all_text(secs)
    assert text.count("48,620") == expected        # 손익계산서 매출액
    assert ("| " in text or any(s["kind"] == "table" for s in secs)) == (mode != "off")
    assert "재무제표  |  1" not in text and "재무제표 | 1" not in text   # 꼬리말 제거


@pytest.mark.skipif(not PDF.exists(), reason="데이터 없음")
def test_pdf_table_caption_and_unit(tmp_path):
    secs, _ = parse_file(PDF, Config(root=tmp_path, ocr_enabled=False))
    t = next(s for s in secs if s["kind"] == "table" and "손익계산서" in s["text"])
    assert t["heading"] == "손익계산서" and "단위: 백만원" in t["text"]
    assert not any(s["kind"] == "text" and s["text"].strip() == "손익계산서" for s in secs)


# ---------- OCR 조립 ----------
def _b(x0, y0, x1, y1, t, conf=0.9):
    return [[[x0, y0], [x1, y0], [x1, y1], [x0, y1]], t, conf]


def _org_chart():
    """4개 단, 단마다 '본부' 상자 아래 팀 상자 2개. 상자 안에는 '팀 이름' 줄과 '팀장·인원' 줄."""
    res, frames = [_b(600, 20, 1100, 50, "조직도")], []
    for col, (hq, teams) in enumerate([("경영지원본부", [("재무팀", "9명"), ("인사팀", "7명")]),
                                       ("사업본부", [("국내영업팀", "28명"), ("해외사업팀", "11명")]),
                                       ("기술연구소", [("플랫폼개발팀", "44명"), ("AI연구팀", "19명")]),
                                       ("운영본부", [("고객지원팀", "32명"), ("인프라운영팀", "14명")])]):
        x = 40 + col * 450
        frames.append((x, 100, x + 380, 180))
        res += [_b(x + 100, 110, x + 280, 135, hq), _b(x + 100, 145, x + 280, 170, "본부장")]
        for row, (team, n) in enumerate(teams):
            y = 230 + row * 140
            frames.append((x, y, x + 380, y + 85))
            res += [_b(x + 110, y + 10, x + 270, y + 35, team), _b(x + 80, y + 48, x + 300, y + 73, f"팀장 · {n}")]
    return res, frames


def test_org_chart_columns_stay_together():
    res, frames = _org_chart()
    naive = assemble_naive(res)["text"].split("\n")
    assert any("재무팀" in ln and "국내영업팀" in ln for ln in naive)      # 이전 방식의 문제 재현
    lines = assemble(res, frames=frames)["text"].split("\n")
    assert "재무팀 팀장 · 9명" in lines and "인프라운영팀 팀장 · 14명" in lines
    assert not any("재무팀" in ln and "국내영업팀" in ln for ln in lines)
    order = [next(i for i, ln in enumerate(lines) if ln.startswith(k)) for k in ("경영지원본부", "재무팀", "인사팀", "사업본부")]
    assert order == sorted(order)                                         # 단 단위(위→아래)로 읽는다


def test_receipt_rows_stay_paired():
    res = [_b(40, 100 + i * 40, 200, 125 + i * 40, f"항목{i}") for i in range(5)]
    res += [_b(420, 100 + i * 40, 540, 125 + i * 40, f"{i}000원") for i in range(5)]
    assert assemble(res)["text"].split("\n") == [f"항목{i} {i}000원" for i in range(5)]


def test_two_column_prose_split_when_rows_misaligned():
    left = [_b(50, 100 + i * 30, 450, 120 + i * 30, f"왼쪽{i}") for i in range(8)]
    right = [_b(520, 140 + i * 45, 920, 160 + i * 45, f"오른쪽{i}") for i in range(5)]
    lines = assemble(left + right)["text"].split("\n")
    assert lines == [f"왼쪽{i}" for i in range(8)] + [f"오른쪽{i}" for i in range(5)]


def test_adjacent_table_cells_join_by_row():
    res, frames = [], []
    for r in range(3):
        for c in range(3):
            x0, y0 = 100 + c * 200, 100 + r * 40
            frames.append((x0, y0, x0 + 198, y0 + 38))
            res.append(_b(x0 + 20, y0 + 8, x0 + 150, y0 + 30, f"r{r}c{c}"))
    assert assemble(res, frames=frames)["text"].split("\n") == ["r0c0 r0c1 r0c2", "r1c0 r1c1 r1c2", "r2c0 r2c1 r2c2"]


def test_page_border_frame_is_ignored():
    res, frames = _org_chart()
    frames = frames + [(0, 0, 2000, 800)]   # 페이지 전체 테두리
    lines = assemble(res, frames=frames)["text"].split("\n")
    assert "재무팀 팀장 · 9명" in lines
