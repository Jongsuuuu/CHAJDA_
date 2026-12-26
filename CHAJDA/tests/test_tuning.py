"""자동 최적화 결정 규칙과 전체 흐름 테스트"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from chajda.config import Config  # noqa: E402
from chajda.tuning import AutoTuner, Candidate, Stage, decide, default_stages, selection_diagnostics  # noqa: E402
from fakes import FakeEmbedder, FakeOpenAI  # noqa: E402

IDS = [f"q{i}" for i in range(80)]


def _frame(**cols):
    return pd.DataFrame(cols, index=IDS)


def test_clear_winner_replaces_incumbent():
    rng = np.random.default_rng(0)
    base = rng.uniform(0.3, 0.9, 80)
    P = _frame(old=base, new=np.clip(base + 0.1, 0, 1))
    chosen, best, tbl = decide(P, {"old": 0, "new": 0}, "old")
    assert chosen == best == "new" and tbl.at["new", "ci_lo"] > 0 and tbl.at["new", "p"] < 0.01


def test_noise_keeps_incumbent():
    rng = np.random.default_rng(1)
    base = rng.integers(0, 2, 80).astype(float)
    alt = base.copy()
    alt[:3] = 1 - alt[:3]          # 세 문항만 바뀐 우연한 차이
    alt[3] = 1.0
    P = _frame(cur=base, alt=alt)
    chosen, best, tbl = decide(P, {"cur": 0, "alt": 0}, "cur")
    assert chosen == "cur"
    assert tbl.at["cur", "equivalent"]


def test_cheaper_equivalent_is_adopted_and_guard_blocks():
    rng = np.random.default_rng(2)
    base = rng.uniform(0, 1, 80)
    P = _frame(big=base, small=base - rng.normal(0, 0.01, 80) * 0.1)
    G = {"recall@5": _frame(big=np.ones(80), small=np.ones(80))}
    chosen, _, _ = decide(P, {"big": 2.0, "small": 1.0}, "big", G, {"recall@5": 0.01})
    assert chosen == "small"
    chosen, _, _ = decide(P, {"big": 1.05, "small": 1.0}, "big", G, {"recall@5": 0.01})
    assert chosen == "big"   # 비용 차이가 10% 안쪽이면 같은 등급 → 현재 값 유지
    G_bad = {"recall@5": _frame(big=np.ones(80), small=np.r_[np.zeros(10), np.ones(70)])}
    chosen, _, tbl = decide(P, {"big": 2.0, "small": 1.0}, "big", G_bad, {"recall@5": 0.01})
    assert chosen == "big" and not tbl.at["small", "recall@5_ok"]


def test_selection_diagnostics_shape():
    rng = np.random.default_rng(3)
    base = rng.uniform(0, 1, 80)
    P = _frame(a=base, b=np.clip(base + 0.2, 0, 1))
    freq, cv = selection_diagnostics(P, {"a": 0, "b": 0}, "a", n_rep=40)
    assert freq.get("b", 0) > 0.9 and cv["held_out_gain"] > 0.1 and 0 <= cv["split_agreement"] <= 1


@pytest.mark.skipif(not (ROOT / "data").exists(), reason="데이터 없음")
def test_autotuner_end_to_end(tmp_path):
    from chajda.evaluation import load_qa
    from chajda.llm import LLM, Usage
    cfg = Config(root=tmp_path, data_dir=ROOT / "data", eval_path=ROOT / "eval" / "qa_set.jsonl", ocr_enabled=False)
    qa = load_qa(cfg.eval_path)
    client = FakeOpenAI()
    llm = LLM(client, cfg.chat_model, Usage(cfg))
    names = {"chunk_mode", "chunk_prefix", "tokenizer", "rrf_k", "embedding", "reranker", "router", "context_k"}
    stages = [s for s in default_stages(local_embed_candidates=()) if s.name in names]
    tuner = AutoTuner(cfg, qa, lambda n: FakeEmbedder(n), llm=llm, gpu=False, stages=stages, n_boot=300, n_rep=20,
                      log=lambda *a: None)
    final = tuner.run()
    dec = {d["stage"]: d for d in tuner.decisions()}
    assert dec["reranker"]["skipped"]                         # GPU 없음 → 건너뜀
    assert final.use_reranker == cfg.use_reranker             # 재지 못한 값은 기본값 그대로 저장
    assert dec["tokenizer"]["chosen"] in ("kiwi", "whitespace") and dec["tokenizer"]["reason"]
    assert tuner.stats["memo_hits"] > 0                       # 현재 값은 단계마다 다시 계산하지 않는다
    assert len(tuner.stage_table("rrf_k")) == 4
    path = tuner.save()
    loaded = Config.load(tmp_path)
    for k, (_, new) in tuner.changed().items():
        assert getattr(loaded, k) == new
    assert path.exists() and loaded.tuned_info is not None


def test_stage_with_failing_candidate_is_excluded(tmp_path):
    from chajda.evaluation import load_qa
    cfg = Config(root=tmp_path, data_dir=ROOT / "data", eval_path=ROOT / "eval" / "qa_set.jsonl", ocr_enabled=False)
    qa = load_qa(cfg.eval_path)

    def factory(name):
        if name == "broken-model":
            raise OSError("다운로드 실패")
        return FakeEmbedder(name)
    st = Stage("embedding", "임베딩", "retrieval",
               lambda t, c: [Candidate(c.embed_model, {"embed_model": c.embed_model}), Candidate("broken-model", {"embed_model": "broken-model"})])
    tuner = AutoTuner(cfg, qa, factory, stages=[st], n_boot=200, n_rep=10, log=lambda *a: None)
    tuner.run()
    assert tuner.results[0].skipped  # 후보 하나만 남으면 비교하지 않고 현재 값 유지
    assert tuner.final.embed_model == cfg.embed_model
