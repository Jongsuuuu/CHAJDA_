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
