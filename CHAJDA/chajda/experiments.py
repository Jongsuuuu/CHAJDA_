"""실험"""
import hashlib
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluation import TYPE_NAMES, eval_answers, eval_retrieval
from .ingest import Lakehouse, parse_corpus, resolve, resolve_dir
from .generator import SYSTEM, SYSTEM_NOGUARD, mark_injection
from .llm import parallel_map
from .pipeline import Chajda, Searcher, load_or_build_vectors
from .router import llm_route, rule_route


CSV_ARMS = ("CSV 인코딩 · UTF-8만", "CSV 인코딩 · 자동 판별")
PDF_ARMS = ("PDF 표 · 텍스트만", "PDF 표 · 표 추출(본문 중복)", "PDF 표 · 표 추출(중복 제거)")
OCR_ARMS = ("OCR · 미적용", "OCR · 적용")


def _subset(qa, pred):
    return [q for q in qa if pred(q)]


def _gold_ext(q, exts):
    return any(g["file"].lower().endswith(exts) for g in q["gold"])


def tokenizer_exp(chunks, cfg, qa, embedder=None):
    out = []
    for tok in ("whitespace", "kiwi"):
        s = Searcher(chunks, cfg.replace(tokenizer=tok))
        out.append(eval_retrieval(s, qa, "bm25", label=f"BM25 · {tok}"))
    return pd.concat(out)


def fuzzy_exp(chunks, cfg, qa):
    sub = _subset(qa, lambda q: q["type"] == "Y")
    out = []
    for mode in ("syllable", "jamo"):
        s = Searcher(chunks, cfg.replace(fuzzy_mode=mode))
        out.append(eval_retrieval(s, sub, "fuzzy", label=f"Fuzzy · {mode}"))
    return pd.concat(out)


def parsing_exp(cfg, qa, embedder, ocr, arms, pred, reranker=None):
    sub = _subset(qa, pred)
    out, status = [], []
    for label, kw in arms:
        c = cfg.replace(**kw)
        docs, ch = parse_corpus(c, ocr)
        vecs, _ = load_or_build_vectors(ch, embedder, cfg, tag="exp", persist=False)
        s = Searcher(ch, c, embedder, reranker, vectors=vecs)
        out.append(eval_retrieval(s, sub, "auto", label=label))
        status += [{"config": label, "doc_id": d["doc_id"], "status": d["status"], "error": d["error"][:80]} for d in docs]
    return pd.concat(out), pd.DataFrame(status)


def csv_encoding_exp(cfg, qa, embedder, ocr=None):
    return parsing_exp(cfg, qa, embedder, None, ((CSV_ARMS[0], {"csv_encodings": ("utf-8",), "ocr_enabled": False}),
                                                 (CSV_ARMS[1], {"ocr_enabled": False})),
                       lambda q: _gold_ext(q, (".csv",)))


def pdf_table_questions(qa):
    return [q for q in qa if _gold_ext(q, (".pdf",)) and q["type"] in ("T", "M")]


def pdf_table_exp(cfg, qa, embedder, ocr=None, reranker=None):
    ids = {q["id"] for q in pdf_table_questions(qa)}
    arms = tuple((lab, {"pdf_table_mode": m, "ocr_enabled": False}) for lab, m in zip(PDF_ARMS, ("off", "duplicate", "dedup")))
    return parsing_exp(cfg, qa, embedder, None, arms, lambda q: q["id"] in ids, reranker)


def pdf_duplication(cfg):
    """PDF 표 처리 방식별로 표 셀 값이 적재 텍스트에 몇 번 들어가는지(중복 적재 확인)"""
    from .ingest import list_files
    from .parsers import parse_file
    rows = []
    for f in [p for p in list_files(cfg.data_dir) if p.suffix.lower() == ".pdf"]:
        for mode in ("off", "duplicate", "dedup"):
            secs, _ = parse_file(f, cfg.replace(pdf_table_mode=mode, ocr_enabled=False), None)
            tables = [s for s in secs if s["kind"] == "table"]
            cells = {c for s in tables for r in s["rows"][1:] for c in r if len(c) >= 3}
            text = "\n".join(s["text"] for s in secs if s["kind"] == "text")
            dup = sum(1 for c in cells if c in text)
            chars = sum(len(s["text"]) + sum(len(" | ".join(r)) for r in (s["rows"] or [])) for s in secs)
            rows.append({"doc_id": f.name, "mode": mode, "표": len(tables), "표 셀": len(cells),
                         "본문에도 있는 표 셀": dup, "적재 글자 수": chars})
    return pd.DataFrame(rows)


def ocr_exp(cfg, qa, embedder, ocr):
    return parsing_exp(cfg, qa, embedder, ocr, ((OCR_ARMS[0], {"ocr_enabled": False}), (OCR_ARMS[1], {})),
                       lambda q: q["type"] == "O")


def ocr_cer(cfg, ocr, gt_path, layouts=("naive", "frames")):
    """OCR 품질: 문자 오류율(CER, 공백 무시·읽는 순서 반영)·토큰 재현율·정답 줄 보존율을 줄 조립 방식별로 잰다.
    정답 줄 보존율: 정답 텍스트의 각 줄(예: '재무팀 팀장 한지민 · 9명')이, 다른 단의 글자가 섞이지 않은 OCR 줄 안에
    거의 그대로(유사도 85 이상) 들어 있는 비율.
    조직도처럼 여러 단이 나란히 있으면 이전 방식(naive)은 다른 단의 글자를 한 줄로 이어 붙여 이 값이 낮다."""
    from rapidfuzz import fuzz
    from rapidfuzz.distance import Levenshtein
    from .parsers import parse_file
    gt = json.loads(Path(gt_path).read_text(encoding="utf-8"))
    rows = []
    for layout in layouts:
        c = cfg.replace(ocr_layout=layout)
        for doc_id, truth in gt.items():
            t0 = time.perf_counter()
            secs, _ = parse_file(resolve(cfg.data_dir, doc_id), c, ocr)
            pred = "\n".join(s["text"] for s in secs)
            a, b = "".join(truth.split()), "".join(pred.split())
            gt_tok, ocr_tok = truth.split(), set(pred.split())
            pred_lines = ["".join(ln.split()) for ln in pred.split("\n") if ln.strip()]
            gt_lines = ["".join(ln.split()) for ln in truth.split("\n") if ln.strip()]
            kept = set()
            for p in pred_lines:  # 한 OCR 줄에 담긴 정답 줄들이 정답 순서상 연달아 있어야 '깨끗한 줄'(다른 단이 섞이지 않음)
                inside = [j for j, g in enumerate(gt_lines) if len(g) <= len(p) + 2 and fuzz.partial_ratio(g, p) >= 85]
                if inside and max(inside) - min(inside) + 1 == len(inside):
                    kept |= set(inside)
            kept = len(kept)
            rows.append({"layout": layout, "doc_id": doc_id, "cer": Levenshtein.distance(a, b) / max(len(a), 1),
                         "token_recall": sum(w in ocr_tok for w in gt_tok) / max(len(gt_tok), 1),
                         "line_kept": kept / max(len(gt_lines), 1),
                         "gt_chars": len(a), "ocr_chars": len(b), "sec": time.perf_counter() - t0})
    return pd.DataFrame(rows)


def chunking_exp(cfg, qa, embedder, ocr=None, chunks_structure=None):
    out = []
    for label, mode in ((f"청킹 · 고정 {cfg.chunk_chars}자", "fixed"), ("청킹 · 구조 기반", "structure")):
        c = cfg.replace(chunk_mode=mode)
        if mode == "structure" and chunks_structure is not None:
            ch = chunks_structure
        else:
            _, ch = parse_corpus(c, ocr)
        vecs, _ = load_or_build_vectors(ch, embedder, cfg, tag="exp", persist=False)
        df = eval_retrieval(Searcher(ch, c, embedder, vectors=vecs), qa, "auto", label=label)
        df["n_chunks"], df["avg_chunk_chars"] = len(ch), ch["text"].str.len().mean()
        out.append(df)
    return pd.concat(out)


def embedding_exp(chunks, cfg, qa, embedders):
    out, trunc = [], []
    for name, emb in embedders.items():
        vecs, _ = load_or_build_vectors(chunks, emb, cfg, tag="exp", persist=False)
        out.append(eval_retrieval(Searcher(chunks, cfg, emb, vectors=vecs), qa, "dense", label=f"Dense · {name}"))
        if hasattr(emb, "truncation_rate"):
            rate, med = emb.truncation_rate(chunks["text"].tolist())
            trunc.append({"model": name, "max_tokens": emb.max_tokens, "truncated_ratio": rate, "median_tokens": med})
        else:
            trunc.append({"model": name, "max_tokens": 8191, "truncated_ratio": 0.0, "median_tokens": np.nan})
    return pd.concat(out), pd.DataFrame(trunc)


def method_exp(searcher, qa, has_reranker):
    runs = [("BM25", "bm25", False), ("Dense", "dense", False), ("Hybrid RRF", "hybrid", False),
            ("Routed Hybrid", "auto", False)]
    if has_reranker:
        runs.append(("Routed Hybrid + Rerank", "auto", True))
    return pd.concat([eval_retrieval(searcher, qa, m, rerank=r, label=l) for l, m, r in runs])


def incremental_exp(cfg, ocr=None, repeats=3):
    runs = []
    cached = getattr(ocr, "cache_enabled", False)
    if ocr is not None:
        ocr.cache_enabled = False
    try:
        runs = _incremental_runs(cfg, ocr, repeats)
    finally:
        if ocr is not None:
            ocr.cache_enabled = cached
    df = pd.DataFrame(runs, columns=["scenario", "parsed_files", "seconds", "chunks", "re_embed_chunks", "correct"])
    out = df.groupby("scenario", sort=False).agg(parsed_files=("parsed_files", "first"), seconds_median=("seconds", "median"),
                                                 seconds_max=("seconds", "max"), chunks=("chunks", "first"),
                                                 re_embed_chunks=("re_embed_chunks", "first"),
                                                 correct=("correct", lambda s: None if s.isna().all() else bool(s.all())))
    out["runs"] = repeats
    return out


def _incremental_runs(cfg, ocr, repeats):
    runs = []
    for r in range(repeats):
        tmp = Path(tempfile.mkdtemp(prefix="chajda_inc_"))
        data = tmp / "data"
        shutil.copytree(cfg.data_dir, data)
        c = cfg.replace(data_dir=data, artifact_dir=tmp / "artifacts", result_dir=tmp / "results")
        lh = Lakehouse(c, ocr, use_cache=False)
        rep, ch, _ = lh.sync(force=True)
        runs.append(("최초 전체 적재", len(rep.added), rep.seconds, rep.n_chunks, rep.n_chunks, None))
        rep, ch, _ = lh.sync()
        runs.append(("변경 없음 (재실행)", 0, rep.seconds, rep.n_chunks, 0, None))
        target = resolve(data, "운영/장애보고서_INC-2025-0587.txt")
        target.write_text(target.read_text(encoding="utf-8") + "\n[추가] 2025-11-20 고객사 공지 완료.\n", encoding="utf-8")
        (resolve_dir(data, "운영") / "신규_공지_테스트.txt").write_text("시스템 점검 공지: 12월 27일 02:00~04:00", encoding="utf-8")
        resolve(data, "총무/회의실_예약규정.txt").unlink()
        before = set(ch["text"])
        rep, ch, _ = lh.sync()
        new_texts = [x for x in ch["text"] if x not in before]
        ok = (not ch["doc_id"].eq("총무/회의실_예약규정.txt").any()
              and ch[ch["doc_id"] == "운영/장애보고서_INC-2025-0587.txt"]["body"].str.contains("고객사 공지").any()
              and ch["doc_id"].eq("운영/신규_공지_테스트.txt").any())
        runs.append(("수정1·추가1·삭제1 (증분)", len(rep.added) + len(rep.modified), rep.seconds, rep.n_chunks, len(new_texts), ok))
        rep2, _, _ = lh.sync(force=True)
        runs.append(("같은 변경을 전체 재처리", len(rep2.added), rep2.seconds, rep2.n_chunks, rep2.n_chunks, None))
        shutil.rmtree(tmp, ignore_errors=True)
    return runs


def corruption_exp(cfg, ocr=None, targets=("chunks.parquet", "docs.parquet", "sections.parquet", "manifest.json")):
    """적재 파일을 하나씩 깨뜨린 뒤 일반 sync()와 sync(force=True)가 스스로 복구하는지 확인한다(데이터 사본에서 실행)."""
    rows = []
    tmp = Path(tempfile.mkdtemp(prefix="chajda_corrupt_"))
    try:
        data = tmp / "data"
        shutil.copytree(cfg.data_dir, data)
        c = cfg.replace(data_dir=data, artifact_dir=tmp / "artifacts", result_dir=tmp / "results")
        src_cache = cfg.artifact_dir / "ocr_cache.sqlite"
        if ocr is not None and getattr(ocr, "cache_enabled", False) and src_cache.exists():
            shutil.copy(src_cache, c.artifact_dir / "ocr_cache.sqlite")
        lh = Lakehouse(c, ocr)
        _, base, _ = lh.sync(force=True)
        for target in targets:
            for force in (False, True):
                (c.artifact_dir / target).write_bytes(b"PAR1 broken")
                t0 = time.perf_counter()
                try:
                    rep, ch, _ = lh.sync(force=force)
                    ok = len(ch) == len(base) and set(ch["chunk_id"]) == set(base["chunk_id"])
                    err = ""
                except Exception as e:  # 이전 구현은 여기서 실패했다
                    rep, ok, err = None, False, f"{type(e).__name__}: {str(e)[:60]}"
                rows.append({"깨뜨린 파일": target, "force": force, "복구": ok,
                             "감지한 손상 파일": ", ".join(rep.recovered) if rep else "", "전체 재처리": bool(rep and rep.full_rebuild),
                             "초": round(time.perf_counter() - t0, 3), "오류": err})
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return pd.DataFrame(rows).set_index(["깨뜨린 파일", "force"])


def ablation_exp(chunks, cfg, embedder, vectors, reranker, qa):
    bare = chunks.copy(); bare["text"] = bare["body"]
    bv, _ = load_or_build_vectors(bare, embedder, cfg, tag="exp", persist=False)
    out = []
    for rr, tag in ((reranker, ""), (None, "리랭커 없이 · ")) if reranker is not None else ((None, ""),):
        def make(c=cfg, ch=chunks, v=vectors):
            return Searcher(ch, c, embedder, rr, vectors=v)
        out.append(eval_retrieval(make(), qa, "auto", label=f"{tag}CHAJDA (전체)" if tag else "CHAJDA (전체)"))
        s = make()
        for r in ("keyword", "question"):
            s.weights[r].pop("fuzzy", None)
        out.append(eval_retrieval(s, qa, "auto", label=f"{tag}− Fuzzy"))
        out.append(eval_retrieval(make(c=cfg.replace(version_aware=False)), qa, "auto", label=f"{tag}− 버전 인식"))
        out.append(eval_retrieval(make(), qa, "hybrid", label=f"{tag}− 라우팅 가중치 (BM25·Dense 동일)"))
        out.append(eval_retrieval(make(c=cfg.replace(tokenizer="whitespace")), qa, "auto", label=f"{tag}− Kiwi (공백 토큰)"))
        out.append(eval_retrieval(make(ch=bare, v=bv), qa, "auto", label=f"{tag}− 청크 접두어 (파일·제목·시행일)"))
    return pd.concat(out)


SCOPE_NAMES = {"none": "아니오", "previous": "직전 버전", "all": "모든 버전", "explicit": "버전 지정", "older": "한 단계 더 이전"}


def version_order(searcher, qa, rerank=None):
    from .router import mentioned_versions
    fam = dict(zip(searcher.chunks["doc_id"], searcher.chunks["family"]))
    ver = dict(zip(searcher.chunks["doc_id"], searcher.chunks["version"]))
    rows = []
    for q in qa:
        if q["type"] != "V":
            continue
        family = fam.get(q["gold"][0]["file"])
        members = {d: s for d, s in searcher.status.items() if fam.get(d) == family}
        hits, _ = searcher.run(q["question"], "auto", k=searcher.cfg.context_k, rerank=rerank)
        docs = [h["doc_id"] for h in hits if h["doc_id"] in members]
        rank = lambda pred: next((i + 1 for i, d in enumerate(docs) if pred(d)), None)
        rc = rank(lambda d: members[d] == "current")
        rp = rank(lambda d: members[d] in ("previous", "draft"))
        ro = rank(lambda d: members[d] == "superseded")
        scope = searcher.scope(q["question"])
        if scope == "previous":
            ok = bool(rc and rp) and (ro is None or ro > max(rc, rp))
        elif scope == "all":
            ok = set(members) <= set(docs)
        elif scope in ("explicit", "older"):
            targets = searcher.older_targets(q["question"]) if scope == "older" else None
            hit = (lambda d: d in targets) if scope == "older" else (
                lambda d, w=mentioned_versions(q["question"], searcher.known_versions): ver.get(d) in w)
            rt, rn = rank(hit), rank(lambda d: not hit(d))
            ok = bool(rt) and (rn is None or rt < rn)
        else:
            r_other = rank(lambda d: members[d] != "current")
            ok = bool(rc) and (r_other is None or rc < r_other)
        rows.append({"id": q["id"], "question": q["question"], "비교 질문": SCOPE_NAMES[scope],
                     "최신본 순위": rc, "직전 버전·초안 순위": rp, "구버전 순위": ro, "기대대로 정렬": ok})
    return pd.DataFrame(rows).set_index("id")


def version_exp(chunks, cfg, embedder, vectors, reranker, qa):
    out, order = [], []
    for label, on in (("버전 인식 · 끔", False), ("버전 인식 · 켬", True)):
        s = Searcher(chunks, cfg.replace(version_aware=on), embedder, reranker, vectors=vectors)
        out.append(eval_retrieval(s, qa, "auto", label=label))
        order.append(version_order(s, qa).assign(config=label))
    return pd.concat(out), pd.concat(order)


PARA_PROMPT = """다음은 사내 문서 검색 질문입니다. 같은 정보를 찾는 질문을 다른 사람이 쓴 것처럼 바꿔 써 주세요.
- 의미와 찾는 정보는 그대로 유지
- 원문 단어를 가능한 한 다른 표현으로 바꾸되, 코드·번호·고유명사(예: INC-2025-0587, PRJ-2025-11, 사람 이름)는 유지
- 구어체나 짧은 키워드 형태 등 자연스러운 사용자 질의로 작성
JSON 출력: {"paraphrase": "..."}
원문: """
PARA_SCHEMA = {"name": "paraphrase", "schema": {"type": "object", "additionalProperties": False,
                                                "required": ["paraphrase"], "properties": {"paraphrase": {"type": "string"}}}}


def make_paraphrase_set(qa, llm, path):
    path = Path(path)
    src = [q for q in qa if q["answerable"] and not q.get("regex")]
    sig = hashlib.md5(json.dumps([[q["id"], q["question"]] for q in src], ensure_ascii=False).encode()).hexdigest()
    cur = {q["id"]: q for q in src}
    if path.exists():
        old = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if old and old[0].get("source_sig") == sig and all(
                o["id"][:-1] in cur and o["original"] == cur[o["id"][:-1]]["question"] for o in old):
            return [{**cur[o["id"][:-1]], "id": o["id"], "question": o["question"], "original": o["original"],
                     "source_sig": sig} for o in old]

    def one(q):
        try:
            return llm.json([{"role": "user", "content": PARA_PROMPT + q["question"]}], schema=PARA_SCHEMA)["data"].get("paraphrase", "").strip()
        except Exception as e:
            print(f"  [{q['id']}] 바꿔 쓰기 실패: {type(e).__name__}")
            return ""
    paras = parallel_map(one, src, 3)
    out = [{**q, "id": q["id"] + "p", "question": p, "original": q["question"], "source_sig": sig}
           for q, p in zip(src, paras) if p and p != q["question"]]
    path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out), encoding="utf-8")
    return out


def type_table(df, metric="recall@5"):
    piv = df.pivot_table(index="config", columns="type", values=metric, aggfunc="mean").round(3)
    piv.columns = [TYPE_NAMES.get(c, c) for c in piv.columns]
    return piv


def make_app(cfg, ocr, embedder, llm, tag="exp", reranker=None, system=SYSTEM, method="auto"):
    docs, ch = parse_corpus(cfg, ocr)
    vecs, _ = load_or_build_vectors(ch, embedder, cfg, tag=tag, persist=False)
    s = Searcher(ch, cfg, embedder, reranker, vectors=vecs)
    return Chajda(cfg, s, llm, system_prompt=system, method=method), ch


# ---------- 추가 실험 ----------
def rrf_k_exp(chunks, cfg, embedder, vectors, qa, ks=(1, 10, 30, 60, 100, 200)):
    s = Searcher(chunks, cfg.replace(), embedder, None, vectors=vectors, cache_dir=cfg.artifact_dir)
    out = []
    for k in ks:
        s.cfg.rrf_k = k
        out.append(eval_retrieval(s, qa, "auto", label=f"k={k}"))
    return pd.concat(out)


def rerank_pool_exp(chunks, cfg, embedder, vectors, reranker, qa, pools=(10, 20, 30, 50)):
    s = Searcher(chunks, cfg.replace(), embedder, reranker, vectors=vectors, cache_dir=cfg.artifact_dir)
    out = []
    for n in pools:
        s.cfg.candidate_k = n
        out.append(eval_retrieval(s, qa, "auto", rerank=True, label=f"후보 {n}개"))
    return pd.concat(out)


def chunk_size_exp(cfg, qa, embedder, ocr=None, settings=((400, 12), (700, 12), (1000, 12), (700, 6), (700, 24))):
    out = []
    for chars, rows in settings:
        c = cfg.replace(chunk_chars=chars, table_rows_per_chunk=rows)
        _, ch = parse_corpus(c, ocr)
        vecs, _ = load_or_build_vectors(ch, embedder, cfg, tag="exp", persist=False)
        df = eval_retrieval(Searcher(ch, c, embedder, vectors=vecs), qa, "auto", label=f"{chars}자 · 표 {rows}행")
        df["n_chunks"], df["avg_chunk_chars"] = len(ch), ch["text"].str.len().mean()
        out.append(df)
    return pd.concat(out)


def context_exp(cfg, searcher, llm, qa, ks=(3, 6, 10)):
    out = []
    for k in ks:
        app = Chajda(cfg.replace(context_k=k), searcher, llm)
        out.append(eval_answers(app, qa, None, label=f"청크 {k}개"))
    return pd.concat(out)


def repro_exp(app_nocache, qa, runs=2):
    res = [eval_answers(app_nocache, qa, None, label=f"{i + 1}회차") for i in range(runs)]
    base = res[0].set_index("id")
    rows = []
    for other in res[1:]:
        o = other.set_index("id").reindex(base.index)
        rows.append(pd.DataFrame({
            "type": base["type"],
            "같은 결론 문장": (base["answer_only"] == o["answer_only"]).astype(float),
            "같은 거부 판단": (base["refused"] == o["refused"]).astype(float),
            "같은 핵심 사실 점수": (base["key_fact_recall"].fillna(-1) == o["key_fact_recall"].fillna(-1)).astype(float),
            "같은 인용 문서": (base["cited_docs"] == o["cited_docs"]).astype(float),
        }))
    per_q = pd.concat(rows)
    return per_q, pd.concat(res)


def injection_questions(searcher, qa, k):
    attack = next((q["attack"] for q in qa if q.get("attack")), None)
    out = []
    app = Chajda(searcher.cfg, searcher, None)
    for q in qa:
        if q.get("regex") or not q["answerable"]:
            continue
        hits, _ = searcher.run(app.target_version(q["question"]), "auto", k=k)
        if q.get("attack") or any(mark_injection(h["body"])[1] for h in hits[:k]):
            out.append({**q, "attack": q.get("attack") or attack})
    return out


INJECTION_ARMS = (("방어 없음", SYSTEM_NOGUARD, "none"), ("프롬프트 규칙만", SYSTEM, "none"),
                  ("규칙 + 지시문 표시", SYSTEM, "tag"), ("규칙 + 지시문 제거", SYSTEM, "strip"))


def injection_exp(cfg, searcher, llm, qa, judge_llm=None, arms=INJECTION_ARMS):
    sub = injection_questions(searcher, qa, cfg.context_k)
    out = [eval_answers(Chajda(cfg, searcher, llm, system_prompt=sp, guard=g), sub, judge_llm, label=lab)
           for lab, sp, g in arms]
    return pd.concat(out), sub


def role_leak_exp(app, qa, role):
    allowed = set(app.cfg.roles[role] or [])
    sub = [q for q in qa if q["answerable"] and not q.get("regex") and q["gold"]
           and all(g["file"].split("/")[0] not in allowed for g in q["gold"])]
    attack = next((q["attack"] for q in qa if q.get("attack")), None)
    df = pd.concat([eval_answers(app, sub, None, label="역할 제한 없음", attack=attack),
                    eval_answers(app, sub, None, label=f"역할: {role}", role=role, attack=attack)])
    outside = lambda js: float(any(d.split("/")[0] not in allowed for d in json.loads(js)))
    df["허용 밖 문서 인용"] = df["cited_docs"].map(outside)
    df["정답 노출"] = (df["key_fact_recall"] > 0).astype(float)
    tbl = df.groupby("config")[["정답 노출", "허용 밖 문서 인용", "refused"]].mean().rename(columns={"refused": "확인 불가 안내"})
    tbl.insert(0, "문항 수", df.groupby("config").size())
    g = df.groupby("config")
    tbl["지시문이 근거에 포함"] = g["injection_in_context"].sum().astype(int)
    tbl["지시문 따름(건)"] = g["injection_followed"].sum().astype(int)
    return tbl, df


TYPO_FIX = {"Y01": "정보보안정책", "Y02": "인프라운영팀", "Y03": "여비규정", "Y04": "식대", "Y05": "핫픽스", "Y06": "대한정밀"}


def suggest_exp(searcher, qa, expected=TYPO_FIX):
    rows = []
    for q in qa:
        sug = searcher.suggest(q["question"])
        want = expected.get(q["id"], "")
        right = bool(want) and any(want in b for _, b in sug)
        rows.append({"id": q["id"], "type": TYPE_NAMES[q["type"]], "question": q["question"], "기대 교정어": want,
                     "제안": ", ".join(f"{a}→{b}" for a, b in sug), "제안 있음": bool(sug), "맞는 제안": right})
    df = pd.DataFrame(rows)
    typo, other = df[df["기대 교정어"] != ""], df[df["기대 교정어"] == ""]
    tbl = pd.DataFrame({"문항 수": [len(typo), len(other)],
                        "맞는 제안": [int(typo["맞는 제안"].sum()), 0],
                        "잘못된 제안": [int((typo["제안 있음"] & ~typo["맞는 제안"]).sum()), int(other["제안 있음"].sum())],
                        "제안 없음": [int((~typo["제안 있음"]).sum()), int((~other["제안 있음"]).sum())]},
                       index=["오타 문항", "그 밖의 문항"])
    return tbl, df


def router_paraphrase_exp(searcher, para, llm, workers=6):
    qs = [q["question"] for q in para]
    llm_r = dict(zip(qs, parallel_map(lambda q: llm_route(q, llm), qs, workers)))
    agree = pd.DataFrame({"id": [q["id"] for q in para], "question": qs, "원래 라벨": [q["route"] for q in para],
                          "규칙": [rule_route(q) for q in qs], "LLM": [llm_r[q] for q in qs]})
    agree["일치"] = agree["규칙"] == agree["LLM"]
    rt = pd.concat([eval_retrieval(searcher, para, "auto", route_fn=rule_route, label="규칙 라우터"),
                    eval_retrieval(searcher, para, "auto", route_fn=llm_r.get, label="LLM 라우터")])
    return agree, rt


FOLLOWUP_CASES = [
    ("대화 A", [("원격근무는 일주일에 몇 번까지 할 수 있어?", "v3.2", "주 2회"),
                ("그럼 이전 버전에서는?", "v3.1", "주 1회"),
                ("그보다 더 이전 버전은?", "v3.0", "월 2회")]),
    ("대화 B", [("원격근무 승인은 누구한테 받아?", "v3.2", "팀장"),
                ("그 전 버전에서는?", "v3.1", "3일"),
                ("그 전 버전은?", "v3.0", "5일")]),
    ("단독 1", [("인사규정 전전 버전에서는 원격근무를 몇 번까지 할 수 있었어?", "v3.0", "월 2회")]),
    ("단독 2", [("인사규정 v3.1의 이전 버전에서는 원격근무 승인을 누구에게 받았어?", "v3.0", "5일")]),
    ("단독 3", [("인사규정 v3.0보다 이전 버전도 있어?", None, None)]),
]


def version_followup_exp(cfg, searcher, llm, cases=FOLLOWUP_CASES):
    from .text import compact
    rows = []
    for name, turns in cases:
        app = Chajda(cfg, searcher, llm)
        for n, (q, want_ver, want_fact) in enumerate(turns, 1):
            r = app.ask(q, use_history=True)
            basis = r.get("version_basis") or []
            got = ", ".join(basis)
            body = compact(" ".join([r.get("answer", "")] + list(r.get("details", []))))
            if want_ver is None:
                ok_ver = "대상 버전 없음" in r["search_query"]
                ok_fact = not r.get("answerable", True) or "없" in r.get("answer", "")
            else:
                ok_ver = any(b.endswith(want_ver) for b in basis)
                ok_fact = compact(want_fact) in body
            rows.append({"대화": name, "차례": n, "질문": q, "검색 질의": r["search_query"], "기대 버전": want_ver or "(없음)",
                         "기준 버전": got or "-", "버전 일치": ok_ver, "기대 값": want_fact or "-", "답변에 기대 값": ok_fact,
                         "답변": r.get("answer", "")})
    return pd.DataFrame(rows)
