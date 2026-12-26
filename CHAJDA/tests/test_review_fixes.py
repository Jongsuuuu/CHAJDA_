"""리뷰에서 나온 문제의 회귀 테스트"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chajda.config import Config  # noqa: E402
from chajda.parsers import parse_file  # noqa: E402
from chajda.retrievers import Reranker  # noqa: E402
from chajda.tuning import answer_score, decide, selection_diagnostics  # noqa: E402

IDS = [f"q{i}" for i in range(60)]


def test_failed_llm_call_scores_zero():
    df = pd.DataFrame({"answerable": [True, True, False], "key_fact_recall": [0.5, np.nan, np.nan],
                       "refused": [False, False, True], "refusal_correct": [1.0, np.nan, 1.0],
                       "error": ["", "BadRequestError: context length", ""]})
    assert answer_score(df).tolist() == [0.5, 0.0, 1.0]


def test_reranker_memo_eviction_no_keyerror():
    rr = Reranker.__new__(Reranker)
    import threading
    rr.lock, rr.batch_size, rr.memo, rr.memo_size, rr.pairs_scored = threading.Lock(), 8, {}, 3, 0
    rr.model = type("M", (), {"predict": staticmethod(lambda pairs, **k: np.arange(len(pairs), dtype=float))})()
    rr.score("q", ["a", "b"])
    out = rr.score("q", ["a", "c", "d"])   # 이전 구현: KeyError ('q','a')
    assert len(out) == 3


@pytest.mark.parametrize("formula", ["=0^-1", "=A2^-1", "=(-8)^(1/3)"])
def test_bad_power_does_not_fail_workbook(tmp_path, formula):
    from openpyxl import Workbook
    wb = Workbook()
    ws = wb.active
    ws.append(["항목", "값"])
    ws.append(["x", formula])
    ws.append(["y", 3])
    p = tmp_path / "p.xlsx"
    wb.save(p)
    secs, _ = parse_file(p, Config(root=tmp_path))
    rows = secs[0]["rows"]
    assert rows[1][1].startswith("=") and rows[2] == ["y", "3"]


def test_single_column_sheet_kept(tmp_path):
    from openpyxl import Workbook
    wb = Workbook()
    for v in ("체크리스트", "출입증 반납", "노트북 반납"):
        wb.active.append([v])
    p = tmp_path / "one.xlsx"
    wb.save(p)
    secs, _ = parse_file(p, Config(root=tmp_path))
    assert secs and "노트북 반납" in " ".join(r[0] for r in secs[0]["rows"])


def test_diagnostics_follow_guarded_decision():
    rng = np.random.default_rng(5)
    base = rng.uniform(0, 1, 60)
    P = pd.DataFrame({"inc": base, "cheap": base}, index=IDS)
    G = {"recall@5": pd.DataFrame({"inc": np.ones(60), "cheap": np.r_[np.zeros(15), np.ones(45)]}, index=IDS)}
    chosen, _, _ = decide(P, {"inc": 1.0, "cheap": 0.0}, "inc", G, {"recall@5": 0.01})
    freq, cv = selection_diagnostics(P, {"inc": 1.0, "cheap": 0.0}, "inc", G, {"recall@5": 0.01}, chosen=chosen, n_rep=30)
    assert chosen == "inc" and freq.get("inc", 0) > 0.8 and cv["split_agreement"] > 0.8


def test_cheaper_needs_noninferiority_on_small_subset():
    base = np.array([1, 0, 1, 0, 1, 0, 1, 1], dtype=float)
    cheap = base.copy()
    cheap[0] = 0.0                                   # 8문항 중 1문항만 나빠짐: 확실히 나쁘다고는 못 하지만 비열등도 아님
    P = pd.DataFrame({"inc": base, "cheap": cheap}, index=IDS[:8])
    chosen, _, tbl = decide(P, {"inc": 1.0, "cheap": 0.0}, "inc")
    assert chosen == "inc" and tbl.at["cheap", "equivalent"] and not tbl.at["cheap", "noninferior"]
    rng = np.random.default_rng(6)
    big = rng.uniform(0, 1, 60)
    P2 = pd.DataFrame({"inc": big, "cheap": big + rng.normal(0, 0.005, 60)}, index=IDS)
    assert decide(P2, {"inc": 1.0, "cheap": 0.0}, "inc")[0] == "cheap"   # 차이가 작다는 것이 구간으로 보이면 싼 쪽


def test_replace_keeps_tuned_info(tmp_path):
    Config(root=tmp_path).replace(rrf_k=10).save_tuned()
    c = Config.load(tmp_path)
    assert c.replace(use_reranker=False).tuned_info is not None


def test_error_doc_not_reparsed_every_sync(tmp_path):
    import chajda.ingest as ingest
    data = tmp_path / "data" / "영업"
    data.mkdir(parents=True)
    (data / "bad.json").write_text("{broken", encoding="utf-8")
    (data / "ok.txt").write_text("정상 문서", encoding="utf-8")
    ingest._PARSE_CACHE.clear()
    lake = ingest.Lakehouse(Config(root=tmp_path, ocr_enabled=False))
    rep, _, docs = lake.sync()
    assert rep.failed and set(docs["status"]) == {"ok", "error"}
    rep2, _, _ = lake.sync()
    assert not rep2.modified and rep2.unchanged == 2
    rep3, _, _ = lake.sync(retry_errors=True)
    assert rep3.modified == ["영업/bad.json"]


def test_empty_doc_restored_when_docs_table_lost(tmp_path):
    import chajda.ingest as ingest
    data = tmp_path / "data" / "총무"
    data.mkdir(parents=True)
    (data / "blank.txt").write_text("   ", encoding="utf-8")
    (data / "ok.txt").write_text("정상", encoding="utf-8")
    lake = ingest.Lakehouse(Config(root=tmp_path, ocr_enabled=False))
    _, _, docs = lake.sync()
    ingest.atomic_to_parquet(docs[docs["doc_id"] != "총무/blank.txt"], lake.docs_path)
    rep, _, docs2 = lake.sync()
    assert "총무/blank.txt" in set(docs2["doc_id"]) and "총무/blank.txt" in rep.healed


# ---------- 2026-12 점검에서 나온 문제 ----------
def _small_searcher(tmp_path):
    pytest.importorskip("kiwipiepy")
    pytest.importorskip("rank_bm25")
    pytest.importorskip("rapidfuzz")
    from chajda.chunking import chunk_doc
    from chajda.pipeline import Searcher
    cfg = Config(root=tmp_path)
    docs = [("영업/거래처_목록.txt", "대한정밀 대표전화 031-555-1234, 메일 a@daehan.kr"),
            ("보안/정책.txt", "보안담당 연락처 02-555-0101, 메일 security@seontech.co.kr"),
            ("기술/회의록.txt", "주간 회의 안건과 담당자를 정리한다.")]
    chunks = []
    for doc_id, text in docs:
        folder, name = doc_id.rsplit("/", 1)
        sec = [{"kind": "text", "text": text, "rows": None, "loc": "", "heading": "", "ocr": False}]
        chunks += chunk_doc({"doc_id": doc_id, "file_name": name, "folder": folder, "ext": ".txt", "sections": sec,
                             "meta": {"family": name}}, cfg)
    return Searcher(pd.DataFrame(chunks), cfg), cfg


def test_regex_timeout_keeps_regex_route_and_warns(tmp_path):
    """시간 제한을 넘기면 키워드 검색으로 조용히 바뀌지 않고, 정규식 답변에 '일부만' 안내가 붙는다."""
    from chajda.pipeline import Chajda
    s, cfg = _small_searcher(tmp_path)
    app = Chajda(cfg, s, None)
    s.r["regex"].timeout = 1e-9                       # 2초 제한을 넘긴 상황
    out = app.answer("전화번호가 들어간 문서 모두 찾아줘", app.retrieve("전화번호가 들어간 문서 모두 찾아줘"))
    assert out["route"] == "regex" and out["regex_partial"] and "일부만" in out["caveats"]
    s.r["regex"].timeout = 2.0
    out = app.retrieve("전화번호가 들어간 문서 모두 찾아줘")
    assert out["route"] == "regex" and not out["regex_partial"] and out["regex_total"] == 2


def test_regex_partial_result_is_kept():
    from chajda.retrievers import Regex
    rx = Regex(["전화 02-555-0101"] * 3, timeout=60)
    calls = {"n": 0}
    real = rx._found

    def slow_after_first(pat, i, deadline):     # 두 번째 청크부터 시간 초과
        calls["n"] += 1
        if calls["n"] > 1:
            raise TimeoutError
        return real(pat, i, deadline)
    rx._found = slow_after_first
    assert rx.search(r"0\d{1,2}-\d{3,4}-\d{4}", 10) == [(0, 1.0)] and rx.timed_out


def test_stale_timeout_flag_does_not_block_cache(tmp_path):
    s, _ = _small_searcher(tmp_path)
    s.r["regex"].timed_out = True                     # 이전 질의에서 남은 표시
    s.run("회의 안건", "auto", route="keyword")
    assert len(s._cache) == 1 and not s.r["regex"].timed_out


def test_regex_answer_counts_all_documents():
    from chajda.generator import regex_answer
    shown = [(f"doc{i % 3}", "x") for i in range(500)]      # 화면용 500건은 문서 3개에서만 나옴
    assert "1200건(40개 문서)" in regex_answer(shown, 1200, n_docs=40)["answer"]
    assert "1건(1개 문서)" in regex_answer([("a.txt", "x")], 1)["answer"]   # n_docs 없으면 목록 기준(기존 동작)


def test_subject_before_format_name_is_a_question():
    from chajda.router import regex_of, rule_route
    for q in ("대한정밀 이메일 목록", "인사팀 연락처 목록 보여줘", "장애 보고서 날짜 목록", "대한정밀 전화번호가 들어간 문서 모두"):
        assert regex_of(q) is None and rule_route(q) != "regex", q
    for q in ("이메일 주소가 들어간 문서 전부", "사내 이메일 목록", "모든 문서에서 전화번호 찾아줘", "연락처 목록 보여줘",
              "전체 문서의 사업자번호 목록"):
        assert rule_route(q) == "regex", q


def test_single_column_csv_not_duplicated(tmp_path):
    from chajda.parsers import parse_csv
    p = tmp_path / "one.csv"
    p.write_text("체크리스트\n출입증 반납\n노트북 반납\n", encoding="utf-8")
    sec = parse_csv(p, Config(root=tmp_path))[0]
    assert sec["text"] == "" and [r[0] for r in sec["rows"]] == ["체크리스트", "출입증 반납", "노트북 반납"]
    p.write_text("제목 줄\n이름,전화\n김철수,02-555-0101\n", encoding="utf-8")   # 여러 열이면 제목 줄은 캡션(기존 동작)
    sec = parse_csv(p, Config(root=tmp_path))[0]
    assert sec["text"] == "제목 줄" and sec["rows"][0] == ["이름", "전화"]
