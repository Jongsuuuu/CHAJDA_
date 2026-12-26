"""적재 견고성·세션 비용·튜닝 설정 테스트"""
import json
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import chajda.ingest as ingest  # noqa: E402
from chajda.config import Config  # noqa: E402
from chajda.ingest import Lakehouse  # noqa: E402
from chajda.llm import Usage, parallel_map  # noqa: E402


@pytest.fixture
def lake(tmp_path):
    data = tmp_path / "data"
    (data / "인사").mkdir(parents=True)
    (data / "영업").mkdir()
    (data / "인사" / "규정.md").write_text("# 원격근무\n주 2회까지 가능하다.\n\n# 승인\n팀장 승인", encoding="utf-8")
    (data / "영업" / "거래처.csv").write_text("거래처;금액\n대한정밀;100\n한빛;200\n", encoding="utf-8")
    (data / "인사" / "메모.txt").write_text("회의실 예약은 그룹웨어에서 한다.", encoding="utf-8")
    cfg = Config(root=tmp_path, ocr_enabled=False)
    ingest._PARSE_CACHE.clear()
    return Lakehouse(cfg)


def _garble(path):
    Path(path).write_bytes(b"PAR1 this is not a parquet file")


@pytest.mark.parametrize("target", ["chunks.parquet", "docs.parquet", "sections.parquet", "manifest.json"])
@pytest.mark.parametrize("force", [False, True])
def test_corrupt_artifact_recovers(lake, target, force):
    _, c0, _ = lake.sync()
    _garble(lake.cfg.artifact_dir / target)
    rep, c1, d1 = lake.sync(force=force)
    assert rep.full_rebuild
    assert target in rep.recovered
    assert len(c1) == len(c0) and set(d1["doc_id"]) == set(c0["doc_id"])
    assert list(lake.cfg.artifact_dir.glob(f"{target}.corrupt.*"))   # 원인 확인용으로 보관
    rep2, c2, _ = lake.sync()                                          # 복구 후 다시 읽힘
    assert not rep2.full_rebuild and rep2.unchanged == 3 and len(c2) == len(c0)


def test_load_safe_rebuilds(lake):
    lake.sync()
    _garble(lake.chunks_path)
    chunks, docs = lake.load_safe()
    assert len(chunks) and len(docs) == 3


def test_manifest_chunk_mismatch_is_healed(lake):
    _, chunks, _ = lake.sync()
    victim = "인사/규정.md"
    ingest.atomic_to_parquet(chunks[chunks["doc_id"] != victim], lake.chunks_path)  # 청크 일부 유실
    rep, c2, _ = lake.sync()
    assert victim in rep.healed and victim in rep.modified
    assert (c2["doc_id"] == victim).sum() == (chunks["doc_id"] == victim).sum()


def test_unchanged_files_skip_hash_and_parse(lake, monkeypatch):
    lake.sync()
    calls = []
    monkeypatch.setattr(ingest, "md5_file", lambda p, block=0: calls.append(p) or "x")
    rep, _, _ = lake.sync()
    assert rep.unchanged == 3 and rep.hashed == 0 and not calls


def test_chunk_setting_change_rechunks_without_parsing(lake, monkeypatch):
    lake.sync()
    parsed = []
    real = ingest.parse_file
    monkeypatch.setattr(ingest, "parse_file", lambda *a, **k: parsed.append(a[0]) or real(*a, **k))
    lake.cfg = lake.cfg.replace(chunk_prefix=False)
    rep, chunks, _ = lake.sync()
    assert rep.rechunked and not rep.full_rebuild and not parsed
    assert not chunks["text"].str.startswith("[").any()


def test_incremental_add_modify_delete(lake):
    lake.sync()
    data = lake.cfg.data_dir
    (data / "인사" / "메모.txt").unlink()
    (data / "인사" / "규정.md").write_text("# 원격근무\n주 3회까지 가능하다.", encoding="utf-8")
    (data / "영업" / "신규.txt").write_text("신규 공지", encoding="utf-8")
    rep, chunks, docs = lake.sync()
    assert rep.deleted == ["인사/메모.txt"] and rep.modified == ["인사/규정.md"] and rep.added == ["영업/신규.txt"]
    assert chunks["body"].str.contains("주 3회").any() and not chunks["body"].str.contains("주 2회").any()
    assert set(docs["doc_id"]) == {"인사/규정.md", "영업/거래처.csv", "영업/신규.txt"}


def test_atomic_writes_leave_no_temp(lake):
    lake.sync()
    assert not [p for p in lake.cfg.artifact_dir.iterdir() if p.name.endswith(".tmp")]


def test_vectors_rebuilt_when_corrupt(lake):
    from chajda.pipeline import load_or_build_vectors
    _, chunks, _ = lake.sync()

    class Emb:
        name, calls = "fake", 0

        def encode(self, texts, kind="passage"):
            Emb.calls += 1
            return np.ones((len(texts), 4), dtype=np.float32)
    v, state = load_or_build_vectors(chunks, Emb(), lake.cfg)
    assert state == "built"
    assert load_or_build_vectors(chunks, Emb(), lake.cfg)[1] == "loaded"
    (lake.cfg.artifact_dir / "vectors_main.npy").write_bytes(b"broken")
    v2, state = load_or_build_vectors(chunks, Emb(), lake.cfg)
    assert state == "built" and v2.shape == v.shape
    _, state = load_or_build_vectors(chunks, Emb(), lake.cfg, tag="exp", persist=False)
    assert not (lake.cfg.artifact_dir / "vectors_exp.npy").exists()


# ---------- 세션별 비용 ----------
def test_usage_tracks_sessions_separately():
    cfg = Config(root=Path("/tmp/chajda_usage_test"))
    server = Usage(cfg)
    s1, s2 = Usage(cfg), Usage(cfg)

    def session(sess, n):
        with server.track(sess):
            parallel_map(lambda _: server.add("gpt-4.1-mini", 1000, 100), range(n), workers=4)

    t1 = threading.Thread(target=session, args=(s1, 3))
    t2 = threading.Thread(target=session, args=(s2, 5))
    t1.start(); t2.start(); t1.join(); t2.join()
    server.add("gpt-4.1-mini", 1000, 100)  # 어떤 세션에도 속하지 않은 호출(예: 서버 시작 시 임베딩)
    assert s1.tokens["gpt-4.1-mini"][2] == 3 and s2.tokens["gpt-4.1-mini"][2] == 5
    assert server.tokens["gpt-4.1-mini"][2] == 9
    assert abs(server.cost() - (s1.cost() + s2.cost()) - cfg.cost("gpt-4.1-mini", 1000, 100)) < 1e-12


# ---------- 튜닝 설정 ----------
def test_tuned_config_roundtrip_and_fallback(tmp_path):
    cfg = Config(root=tmp_path).replace(rrf_k=10, use_reranker=False, route_weights={"question": {"bm25": 1.0, "dense": 1.0}})
    cfg.save_tuned(decisions=[{"stage": "fusion"}], extra={"changed": {"rrf_k": [60, 10]}})
    loaded = Config.load(tmp_path)
    assert loaded.rrf_k == 10 and loaded.use_reranker is False and loaded.tuned_info["changed"] == {"rrf_k": [60, 10]}
    assert loaded.route_weights["question"] == {"bm25": 1.0, "dense": 1.0}
    assert Config.load(tmp_path, rrf_k=30).rrf_k == 30          # 인자가 튜닝 값보다 우선
    assert Config.load(tmp_path, tuned=False).rrf_k == 60
    (tmp_path / "artifacts" / "tuned_config.json").write_text("{broken", encoding="utf-8")
    assert Config.load(tmp_path).rrf_k == 60                    # 깨진 파일 → 기본값
    data = {"schema": 999, "values": {"rrf_k": 1}}
    (tmp_path / "artifacts" / "tuned_config.json").write_text(json.dumps(data), encoding="utf-8")
    assert Config.load(tmp_path).rrf_k == 60
