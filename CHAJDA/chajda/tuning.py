"""실험으로 설정을 고르고, 고른 설정으로 시스템을 자동 구성하는 자동 최적화

## 왜 이렇게 했나
평가 문항이 80개 남짓이라, 후보 중 평균이 가장 높은 값을 고르면 우연한 차이를 개선으로 착각하기 쉽다.
그래서 '가장 높은 값'이 아니라 아래 규칙으로 고른다.

1. 단계별 탐색(파이프라인 순서): 파싱 → 청킹 → 임베딩 → 어휘 검색 → 융합 → 리랭커 → 버전·라우터 → 답변.
   앞 단계에서 고른 값을 고정하고 다음 단계를 비교한다(전체 격자 탐색은 조합이 약 1,000만 개라 비용·과적합 모두 크다).
   1차 검색 단계는 리랭커 없이 비교한다. 리랭커가 순위를 다시 매기면 1차 검색 품질 차이가 가려지고, 시간도 수십 배 든다.
2. 결정 규칙(decide 참고):
   - 주 지표(검색: MRR@10, 답변: 답변 점수)에서 평균이 가장 높은 후보를 best라 한다.
   - 후보와 best의 문항별 차이에 대해 부트스트랩 95% 신뢰구간 상한 < 0 이고 부호 뒤집기 검정(Holm 보정) p < 0.05이면
     '확실히 나쁨'으로 탈락시킨다. 현재 값은 이렇게 탈락할 때만 바뀐다.
   - 현재 값보다 비용 등급이 낮은 후보는 '비열등'(best와의 차이 신뢰구간 하한 ≥ −0.02)일 때만 채택한다.
     문항이 적어 구간이 넓으면 비열등을 보일 수 없으므로 현재 값을 유지한다.
   - 보조 지표(recall@5, 2천 자 안 적중 등)가 best보다 허용폭 이상 떨어지는 후보는 고르지 않는다.
   - 영향 받는 문항이 일부뿐인 단계(PDF 표, OCR)는 그 문항들로 판정하고, 전체 문항은 보조 지표로 확인한다.
3. 검증:
   - 선택 안정성: 문항을 부트스트랩으로 다시 뽑아 같은 규칙을 반복했을 때 같은 값을 고르는 비율.
   - 반분 교차검증: 문항을 반으로 나눠 한쪽에서 고르고 다른 쪽에서 잰 이득(선택 편향을 뺀 이득 추정).
   - 보류 세트: 고르는 데 쓰지 않은 '바꿔 쓴 질문'으로 기본 설정과 튜닝 설정을 다시 비교한다.
"""
import copy
import hashlib
import json
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .evaluation import bootstrap_ci, eval_answers, eval_retrieval, holm, signflip_p
from .ingest import parse_corpus
from .router import llm_route

RETRIEVAL_KEYS = ("pdf_table_mode", "ocr_layout", "ocr_enabled", "chunk_mode", "chunk_chars", "chunk_overlap",
                  "table_rows_per_chunk", "chunk_prefix", "embed_model", "tokenizer", "fuzzy_mode", "fuzzy_threshold",
                  "rrf_k", "route_weights", "use_reranker", "candidate_k", "version_aware", "top_k", "router")
ANSWER_KEYS = RETRIEVAL_KEYS + ("context_k", "prompt", "injection_guard", "chat_model")


# ---------- 결정 규칙 ----------
def _ci(d, method, n_boot, rng_seed, z=1.96):
    d = np.asarray(d, dtype=float)
    if len(d) == 0:
        return np.nan, np.nan
    if method == "normal":
        se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.0
        return d.mean() - z * se, d.mean() + z * se
    return bootstrap_ci(d, n_boot, rng_seed)


def cost_tiers(costs, labels, tol=0.10):
    """비용이 10% 안쪽으로 비슷하면 같은 등급으로 본다(실측 비용의 잡음으로 결정이 바뀌지 않도록)."""
    vals = sorted({float(costs.get(c, 0.0)) for c in labels})
    tiers, cur, base = {}, 0, None
    for v in vals:
        if base is not None and abs(v - base) > tol * max(abs(base), 1e-9):
            cur, base = cur + 1, v
        elif base is None:
            base = v
        tiers[v] = cur
    return {c: tiers[float(costs.get(c, 0.0))] for c in labels}


def decide(primary, costs, incumbent, guards=None, guard_margin=None, ids=None, ci_method="bootstrap",
           n_boot=2000, seed=0, with_tests=True, alpha=0.05, cost_tol=0.10, noninf_margin=0.02):
    """후보 하나를 고른다.

    primary: DataFrame(index=문항, columns=후보) 주 지표. guards: {지표: DataFrame(같은 모양)} 보조 지표.
    - best = 주 지표 평균이 가장 높은 후보.
    - 후보 c가 best보다 '확실히 나쁘다' = (c − best)의 95% 신뢰구간 상한 < 0 **그리고**
      부호 뒤집기 순열 검정 p값(best와 비교한 후보 수만큼 Holm 보정) < alpha.
      문항이 적으면 부트스트랩 구간이 지나치게 좁아지므로 순열 검정을 함께 요구하고, 여러 후보와 비교하므로 보정한다.
    - '확실히 나쁘지 않은' 후보(동등 후보) 중 비용 등급이 가장 낮은 것, 같으면 현재 값(incumbent)을 고른다.
      단 현재 값 대신 더 싼 후보로 바꾸려면 비열등이어야 한다: (후보 − best) 신뢰구간 하한 ≥ −noninf_margin.
      ('나쁘다는 증거가 없음'만으로는 바꾸지 않는다. 문항이 적어 구간이 넓으면 현재 값을 유지)
    - 보조 지표가 동등 후보 중 최고값보다 허용폭 이상 낮고 그 차이도 확실하면(같은 기준) 탈락시킨다.
    반환: (고른 후보, best, 후보별 표)"""
    from statistics import NormalDist
    guards, guard_margin = guards or {}, guard_margin or {}
    M = (primary if ids is None else primary.loc[ids]).dropna(how="any")
    labels = list(M.columns)
    means = M.mean()
    best = max(labels, key=lambda c: (round(float(means[c]), 9), -costs.get(c, 0.0), c == incumbent))
    m = max(len(labels) - 1, 1)
    z = NormalDist().inv_cdf(1 - alpha / (2 * m))  # 정규 근사(진단용)에서는 Bonferroni로 보정

    def worse_many(D):
        """D: {후보: 차이 배열} → {후보: (확실히 나쁨, 하한, 상한, 보정 p)}"""
        out, ps = {}, {}
        for c, d in D.items():
            lo, hi = _ci(d, ci_method, n_boot, seed, z)
            out[c] = [hi < -1e-12, lo, hi, np.nan]
            if with_tests:
                ps[c] = signflip_p(d, 5000, seed)
        if with_tests and ps:
            keys = list(ps)
            for c, pa in zip(keys, holm([ps[k] for k in keys])):
                out[c][3] = pa
                out[c][0] = out[c][0] and pa < alpha
        return out

    W = worse_many({c: (M[c] - M[best]).to_numpy() for c in labels if c != best})
    rows = []
    for c in labels:
        sig, lo_b, hi_b, p_b = W.get(c, [False, 0.0, 0.0, 1.0])
        r = {"candidate": c, "mean": float(means[c]), "cost": costs.get(c, 0.0), "equivalent": bool(not sig),
             "ci_vs_best": (lo_b, hi_b), "p_vs_best_holm": p_b}
        if with_tests:
            d = (M[c] - M[incumbent]).to_numpy()
            lo, hi = _ci(d, ci_method, n_boot, seed)
            r.update(delta=float(d.mean()), ci_lo=lo, ci_hi=hi, p=signflip_p(d, 5000, seed) if c != incumbent else 1.0,
                     win=int((d > 0).sum()), loss=int((d < 0).sum()))
        rows.append(r)
    tbl = pd.DataFrame(rows).set_index("candidate")
    eq = [c for c in labels if tbl.at[c, "equivalent"]]
    for g, G in guards.items():
        Gs = G.loc[[i for i in (ids if ids is not None else G.index) if i in G.index]]
        gm = Gs.mean()
        tbl[g] = [float(gm.get(c, np.nan)) for c in labels]
        ref = max((c for c in eq if np.isfinite(gm.get(c, np.nan))), key=lambda c: gm[c], default=None)
        oks = {c: True for c in labels}
        if ref is not None:
            D = {c: (Gs[c] - Gs[ref]).dropna().to_numpy() for c in labels if c != ref and c in Gs}
            for c, (sig, _, _, _) in worse_many({k: v for k, v in D.items() if len(v)}).items():
                oks[c] = not (sig and D[c].mean() < -guard_margin.get(g, 0.01))
        tbl[f"{g}_ok"] = [oks[c] for c in labels]
    if with_tests:
        others = [c for c in labels if c != incumbent]
        tbl["p_holm"] = 1.0
        if others:
            tbl.loc[others, "p_holm"] = holm(tbl.loc[others, "p"].to_numpy())
    tier = cost_tiers(costs, labels, cost_tol)
    tbl["cost_tier"] = [tier[c] for c in labels]
    inc_ok = incumbent in eq
    tbl["noninferior"] = [bool(c == best or (np.isfinite(W[c][1]) and W[c][1] >= -noninf_margin)) if c in W else True
                          for c in labels]
    eligible = [c for c in eq if c == best or (c == incumbent) or not inc_ok or tier[c] >= tier.get(incumbent, 0)
                or tbl.at[c, "noninferior"]]
    if not inc_ok:  # 현재 값이 탈락했으면, 바꿀 후보도 비열등이어야 한다(아니면 best)
        eligible = [c for c in eligible if c == best or tbl.at[c, "noninferior"]]
    order = sorted(eligible, key=lambda c: (tier[c], c != incumbent, -means[c]))
    chosen = next((c for c in order if all(tbl.at[c, f"{g}_ok"] for g in guards)), best)
    return chosen, best, tbl


def selection_diagnostics(primary, costs, incumbent, guards=None, guard_margin=None, chosen=None, n_rep=200, seed=0):
    """실제 결정과 같은 규칙(보조 지표 포함)을 문항 재표본에 반복한다. 속도를 위해 신뢰구간은 정규 근사
    (Bonferroni 보정)로, 순열 검정은 생략한다. 반환: (선택 빈도 dict, 반분 교차검증 dict)"""
    rng = np.random.default_rng(seed)
    ids = list(primary.dropna(how="any").index)
    if len(ids) < 4:
        return {}, {}
    run = lambda sub: decide(primary, costs, incumbent, guards, guard_margin, ids=sub, ci_method="normal",
                             with_tests=False)[0]
    chosen = chosen or run(ids)
    freq = {}
    for _ in range(n_rep):
        c = run(list(rng.choice(ids, len(ids), replace=True)))
        freq[c] = freq.get(c, 0) + 1
    gain_in, gain_out, same = [], [], 0
    n_split = max(n_rep // 2, 1)
    for _ in range(n_split):
        perm = list(rng.permutation(ids))
        a, b = perm[: len(ids) // 2], perm[len(ids) // 2:]
        c = run(a)
        same += c == chosen
        gain_in.append(primary.loc[a, c].mean() - primary.loc[a, incumbent].mean())
        gain_out.append(primary.loc[b, c].mean() - primary.loc[b, incumbent].mean())
    cv = {"in_sample_gain": float(np.mean(gain_in)), "held_out_gain": float(np.mean(gain_out)),
          "split_agreement": same / n_split}
    return {k: v / n_rep for k, v in freq.items()}, cv


# ---------- 단계 정의 ----------
@dataclass
class Candidate:
    label: str
    changes: dict
    cost: float = 0.0


@dataclass
class Stage:
    name: str
    title: str
    kind: str                       # retrieval | answer
    build: object                   # (tuner, cfg) -> [Candidate]
    why: str = ""
    subset: object = None           # (q) -> bool : 판정에 쓸 문항
    requires_gpu: bool = False
    measured_cost: str = ""         # latency | tokens | chars : 비용을 실측값으로 덮어쓸 때
    answer_check: bool = False      # 값을 바꾸게 되면 판정 문항의 답변 점수로 한 번 더 확인(확실히 나빠지면 되돌림)


def _same(cfg, changes):
    return all(getattr(cfg, k) == v for k, v in changes.items())


def _w(cfg, route, **upd):
    w = copy.deepcopy(cfg.route_weights)
    w[route] = {**w.get(route, {}), **upd}
    for k in [k for k, v in w[route].items() if v is None]:
        w[route].pop(k)
    return w


def _gold_ext(q, exts):
    return any(g["file"].lower().endswith(exts) for g in q["gold"])


def default_stages(embed_candidates=("text-embedding-3-small", "text-embedding-3-large"),
                   local_embed_candidates=("BAAI/bge-m3",)):
    """embed_candidates·local_embed_candidates: (이름) — 로컬 모델은 GPU가 있을 때만 후보에 넣는다."""
    price = {"text-embedding-3-small": 1.0, "text-embedding-3-large": 2.0}

    def emb(t, cfg):
        names = list(dict.fromkeys([cfg.embed_model, *embed_candidates] + (list(local_embed_candidates) if t.gpu else [])))
        # 비용: API 요금 순, 로컬 모델은 GPU가 필요하므로 small과 large 사이에 둔다
        return [Candidate(n, {"embed_model": n}, price.get(n, 1.5)) for n in names]

    return [
        Stage("pdf_table", "PDF 표 처리", "retrieval",
              lambda t, c: [Candidate(m, {"pdf_table_mode": m}) for m in ("dedup", "duplicate", "off")],
              "표를 본문과 따로 추출할지, 추출한다면 본문의 같은 내용을 뺄지(중복 적재) 비교 (PDF가 정답인 문항으로 판정)",
              subset=lambda q: _gold_ext(q, (".pdf",)), answer_check=True),
        Stage("ocr_layout", "OCR 줄 조립", "retrieval",
              lambda t, c: [Candidate(m, {"ocr_layout": m}) for m in ("frames", "naive")] if (t.ocr is not None and c.ocr_enabled) else [],
              "테두리 상자·여백 열로 단을 나눌지, y좌표로만 줄을 묶을지 비교",
              subset=lambda q: q["type"] == "O", answer_check=True),
        Stage("chunk_mode", "청킹 방식", "retrieval",
              lambda t, c: [Candidate("structure", {"chunk_mode": "structure"}), Candidate("fixed", {"chunk_mode": "fixed"})],
              "같은 청크 크기에서 문서 구조(제목·표 행) 기준 vs 고정 길이", answer_check=True),
        Stage("chunk_chars", "청크 크기(본문)", "retrieval",
              lambda t, c: [Candidate(f"{n}자", {"chunk_chars": n, "chunk_overlap": min(c.chunk_overlap, n // 4)}) for n in (400, 700, 1000)],
              "청크가 짧으면 LLM 입력이 줄고, 길면 맥락이 붙는다. 비용은 평균 청크 길이(실측)", measured_cost="chars", answer_check=True),
        Stage("table_rows", "표 청크 행 수", "retrieval",
              lambda t, c: [Candidate(f"{n}행", {"table_rows_per_chunk": n}) for n in (6, 12, 24)],
              "표를 몇 행씩 자를지. 비용은 평균 청크 길이(실측)", measured_cost="chars", answer_check=True),
        Stage("chunk_prefix", "청크 접두어", "retrieval",
              lambda t, c: [Candidate("접두어 있음", {"chunk_prefix": True}), Candidate("접두어 없음", {"chunk_prefix": False})],
              "[파일명 > 소제목 (위치) [시행일]]을 청크 앞에 붙일지. 비용은 평균 청크 길이(실측)", measured_cost="chars", answer_check=True),
        Stage("embedding", "임베딩 모델", "retrieval", emb,
              "API 모델 크기와 로컬 모델(GPU) 비교. 비용: small < 로컬(GPU 필요) < large"),
        Stage("tokenizer", "BM25 토큰화", "retrieval",
              lambda t, c: [Candidate("kiwi", {"tokenizer": "kiwi"}), Candidate("whitespace", {"tokenizer": "whitespace"})],
              "형태소 분석(Kiwi) vs 공백 분리"),
        Stage("fuzzy", "오타 검색(Fuzzy) 가중치", "retrieval",
              lambda t, c: [Candidate(f"fuzzy {v}" if v else "fuzzy 끔", {"route_weights": _w(c, "keyword", fuzzy=v)})
                            for v in dict.fromkeys((c.route_weights.get("keyword", {}).get("fuzzy"), 0.6, None, 0.3, 1.0))],
              "키워드 질의에서 자모 단위 퍼지 검색을 섞을지·얼마나 (키워드 라우트 문항으로 판정)",
              subset=lambda q: q.get("route") == "keyword"),
        Stage("rrf_k", "RRF k", "retrieval",
              lambda t, c: [Candidate(f"k={k}", {"rrf_k": k}) for k in dict.fromkeys((c.rrf_k, 10, 30, 60, 100))],
              "관례값 60 주변을 비교(k가 작을수록 상위 순위 비중이 커진다)"),
        Stage("route_weights", "질문 라우트 가중치", "retrieval",
              lambda t, c: [Candidate(f"BM25 {b} · Dense {d}", {"route_weights": _w(c, "question", bm25=b, dense=d)})
                            for b, d in dict.fromkeys(((c.route_weights["question"].get("bm25", 0.7), c.route_weights["question"].get("dense", 1.0)),
                                                       (0.7, 1.0), (1.0, 1.0), (0.5, 1.0), (1.0, 0.7)))],
              "자연어 질문에서 BM25와 Dense의 RRF 가중치 (질문 라우트 문항으로 판정)",
              subset=lambda q: q.get("route") == "question"),
        Stage("reranker", "리랭커·후보 수", "retrieval",
              lambda t, c: [Candidate("리랭커 없음", {"use_reranker": False})]
              + [Candidate(f"리랭커 · 후보 {n}", {"use_reranker": True, "candidate_k": n}, float(n)) for n in (10, 20, 30, 50)],
              "교차 인코더 리랭커를 쓸지, 몇 개를 다시 매길지. 비용은 질의당 재채점 쌍 수(지연에 비례; 점수 캐시 때문에 "
              "실측 지연은 후보 사이에 공정하지 않아 쓰지 않음). 지연 실측값은 표의 latency 열 참고",
              requires_gpu=True),
        Stage("version_aware", "버전 인식 정렬", "retrieval",
              lambda t, c: [Candidate("켬", {"version_aware": True}), Candidate("끔", {"version_aware": False})],
              "최신 확정본을 앞으로, 비교 질문이면 직전 버전을 함께 올리는 정렬 (버전 충돌 문항으로 판정)",
              subset=lambda q: q["type"] == "V"),
        Stage("router", "질의 라우터", "retrieval",
              lambda t, c: [Candidate("규칙", {"router": "rule"})] + ([Candidate("LLM", {"router": "llm"}, 1.0)] if t.llm is not None else []),
              "규칙 기반 vs LLM 분류(LLM은 호출 비용·지연이 추가)"),
        Stage("context_k", "LLM에 넘기는 청크 수", "answer",
              lambda t, c: [Candidate(f"{k}개", {"context_k": k}) for k in dict.fromkeys((c.context_k, 3, 6, 10))],
              "근거 청크 수. 비용은 평균 입력 토큰(실측)", measured_cost="tokens"),
        Stage("prompt", "프롬프트 규칙", "answer",
              lambda t, c: [Candidate("전체 규칙", {"prompt": "full"}), Candidate("기본 규칙", {"prompt": "basic"})],
              "버전·거부·부분 답변 규칙을 넣을지. 비용은 평균 입력 토큰(실측)", measured_cost="tokens"),
    ]


# ---------- 자동 최적화 ----------
@dataclass
class StageResult:
    stage: str
    title: str
    chosen: str
    incumbent: str
    best: str
    changed: dict
    table: pd.DataFrame
    reason: str
    frequency: dict = field(default_factory=dict)
    cv: dict = field(default_factory=dict)
    n_questions: int = 0
    skipped: str = ""


def answer_score(df):
    """LLM 채점 없이 쓰는 답변 점수: 답이 있는 문항은 핵심 사실 재현율, 답이 없는 문항은 거부 정답 여부."""
    kf = df["key_fact_recall"]
    fallback = (~df["refused"].astype(bool)).astype(float)   # 핵심 사실이 없는 문항만: 거부하지 않았으면 1
    s = pd.Series(np.where(df["answerable"], kf.fillna(fallback), df["refusal_correct"]).astype(float), index=df.index)
    err = df["error"].astype(str).str.len() > 0 if "error" in df else pd.Series(False, index=df.index)
    return s.mask(err, 0.0)                                   # 호출 실패(한도·길이 초과 등)는 0점


class AutoTuner:
    def __init__(self, base_cfg, qa, embedder_factory, ocr=None, reranker=None, llm=None, gpu=False,
                 stages=None, primary="mrr@10", guards=None, answer_primary="answer_score", answer_guards=None,
                 n_boot=2000, n_rep=200, seed=0, log=print, answer_stages=True):
        self.base = base_cfg
        self.qa = [q for q in qa]
        self.embedder_factory = embedder_factory
        self.ocr, self.reranker, self.llm, self.gpu = ocr, reranker, llm, gpu
        self.stages = stages if stages is not None else default_stages()
        self.primary = primary
        self.guards = guards if guards is not None else {"recall@5": 0.01, "hit@2kchars": 0.01}
        self.answer_primary = answer_primary
        self.answer_guards = answer_guards if answer_guards is not None else {"quote_verified": 0.02, "citation_hit": 0.02}
        self.n_boot, self.n_rep, self.seed, self.log = n_boot, n_rep, seed, log
        self.answer_stages = answer_stages
        self._emb, self._chunks, self._memo = {}, {}, {}
        self._route_cache = {}
        self._keep_base = set()
        self.results, self.raw = [], []
        self.stats = {"evaluations": 0, "memo_hits": 0, "seconds": 0.0}

    # ---------- 구성 요소 ----------
    def embedder(self, name):
        if name not in self._emb:
            self._emb[name] = self.embedder_factory(name)
        return self._emb[name]

    def chunks(self, cfg):
        from .ingest import chunk_key, parse_key
        key = parse_key(cfg, self.ocr) + chunk_key(cfg)
        if key not in self._chunks:
            docs, ch = parse_corpus(cfg, self.ocr)
            bad = [d["doc_id"] for d in docs if d["status"] == "error"]
            if bad:
                self.log(f"  파싱 실패 {len(bad)}건: {bad[:3]}")
            self._chunks[key] = ch
        return self._chunks[key]

    def searcher(self, cfg):
        from .pipeline import Searcher
        ch = self.chunks(cfg)
        emb = self.embedder(cfg.embed_model)
        vecs = emb.encode(ch["text"].tolist(), kind="passage")
        rr = self.reranker if (cfg.use_reranker and self.reranker is not None) else None
        return Searcher(ch, cfg, emb, rr, vectors=vecs)

    def _route_fn(self, cfg):
        if cfg.router != "llm" or self.llm is None:
            return None

        def fn(q):
            if q not in self._route_cache:
                self._route_cache[q] = llm_route(q, self.llm)
            return self._route_cache[q]
        return fn

    @staticmethod
    def fingerprint(cfg, keys):
        return hashlib.md5(json.dumps([getattr(cfg, k) for k in keys], sort_keys=True, ensure_ascii=False, default=str)
                           .encode()).hexdigest()

    def evaluate(self, cfg, kind="retrieval", qa=None, qa_name="dev"):
        """문항별 지표 DataFrame(index=id). 같은 설정은 다시 계산하지 않는다."""
        qa = self.qa if qa is None else qa
        key = (kind, qa_name, self.fingerprint(cfg, RETRIEVAL_KEYS if kind == "retrieval" else ANSWER_KEYS))
        if key in self._memo:
            self.stats["memo_hits"] += 1
            return self._memo[key]
        t0 = time.perf_counter()
        s = self.searcher(cfg)
        if kind == "retrieval":
            df = eval_retrieval(s, qa, "auto", route_fn=self._route_fn(cfg), label="")
            df["chars"] = s.chunks["text"].str.len().mean()
        else:
            from .pipeline import Chajda
            app = Chajda(cfg, s, self.llm)
            if cfg.router == "llm":
                app.route = self._route_fn(cfg)
            df = eval_answers(app, qa, None, label="")
            df["answer_score"] = answer_score(df)
            df["quote_verified"] = df["quote_verified"].astype(float)
            df["tokens"] = df["prompt_tokens"].astype(float)
        df = df.set_index("id")
        self.stats["evaluations"] += 1
        self.stats["seconds"] += time.perf_counter() - t0
        self._memo[key] = df
        return df

    # ---------- 실행 ----------
    def run(self):
        t_start = time.perf_counter()
        cfg = self.base.replace(use_reranker=False)  # 1차 검색 단계는 리랭커 없이 비교(리랭커 단계에서 따로 결정)
        for st in self.stages:
            if st.kind == "answer" and not self.answer_stages:
                continue
            if st.kind == "answer" and self.llm is None:
                self.results.append(self._skip(st, cfg, "LLM 없음"))
                continue
            if st.requires_gpu and not (self.gpu and self.reranker is not None):
                self.results.append(self._skip(st, cfg, "GPU 또는 리랭커 모델 없음 → 이번 비교는 리랭커 없이 진행, "
                                                       "저장 설정의 리랭커 값은 기본값 유지(GPU 환경에서 사용)"))
                self._keep_base.update({"use_reranker", "candidate_k"})
                continue
            cands = st.build(self, cfg)
            if len({c.label for c in cands}) < 2:
                self.results.append(self._skip(st, cfg, "비교할 후보 없음"))
                continue
            cfg = self._run_stage(st, cfg, cands)
        # 비교하지 못한 항목(예: GPU가 없어 리랭커를 못 잰 경우)은 기본값을 그대로 저장한다
        self.final = cfg.replace(**{k: copy.deepcopy(getattr(self.base, k)) for k in self._keep_base})
        self.stats["seconds_total"] = time.perf_counter() - t_start
        return self.final

    def _skip(self, st, cfg, why):
        self.log(f"[{st.title}] 건너뜀: {why}")
        return StageResult(st.name, st.title, "-", "-", "-", {}, pd.DataFrame(), why, skipped=why)

    def _run_stage(self, st, cfg, cands):
        self.log(f"[{st.title}] 후보 {len(cands)}개 비교 중…")
        inc = next((c for c in cands if _same(cfg, c.changes)), None)
        if inc is None:  # 현재 값이 후보에 없으면 첫 후보를 현재 값으로 간주(설정에 반영)
            inc = cands[0]
            cfg = cfg.replace(**inc.changes)
        per, costs = {}, {}
        for c in cands:
            ccfg = cfg.replace(**c.changes)
            try:
                per[c.label] = self.evaluate(ccfg, st.kind)
                costs[c.label] = c.cost
            except Exception as e:
                self.log(f"  - {c.label}: 평가 실패로 제외 ({type(e).__name__}: {str(e)[:120]})")
        if inc.label not in per or len(per) < 2:
            res = self._skip(st, cfg, "평가 가능한 후보 부족")
            self.results.append(res)
            return cfg
        if st.measured_cost:
            col = {"latency": "latency_ms", "tokens": "tokens", "chars": "chars"}[st.measured_cost]
            costs = {k: float(df[col].median()) for k, df in per.items()}
        prim = self.primary if st.kind == "retrieval" else self.answer_primary
        gdef = self.guards if st.kind == "retrieval" else self.answer_guards
        P = pd.DataFrame({k: df[prim] for k, df in per.items()})
        G = {g: pd.DataFrame({k: df[g] for k, df in per.items()}) for g in gdef if g in next(iter(per.values()))}
        ids = None
        if st.subset is not None:
            qmap = {q["id"]: q for q in self.qa}
            ids = [i for i in P.index if i in qmap and st.subset(qmap[i])]
            if len(ids) < 3:
                ids = None
        P_dec = P if ids is None else P.loc[ids]
        chosen, best, tbl = decide(P_dec, costs, inc.label, G, gdef, n_boot=self.n_boot, seed=self.seed)
        freq, cv = selection_diagnostics(P_dec, costs, inc.label, G, gdef, chosen=chosen, n_rep=self.n_rep, seed=self.seed)
        tbl["all_mean"] = P.mean()                       # 판정 문항이 일부일 때 전체 문항 평균도 기록
        if ids is not None:                              # 보조 지표는 전체 문항 기준임을 열 이름에 표시
            tbl = tbl.rename(columns={g: f"{g}·전체" for g in G})
        tbl["selected_freq"] = pd.Series(freq)
        tbl = tbl.reindex([c.label for c in cands if c.label in tbl.index])
        if st.answer_check and chosen != inc.label and self.llm is not None:
            before = chosen
            chosen, note = self._answer_check(st, cfg, cands, chosen, inc.label, ids)
            if note:
                tbl.attrs["answer_check"] = note
            tbl.attrs["reverted"] = chosen != before
        ch = next(c for c in cands if c.label == chosen)
        new_cfg = cfg.replace(**ch.changes)
        changed = {k: [getattr(cfg, k), v] for k, v in ch.changes.items() if getattr(cfg, k) != v}
        reason = self._reason(st, tbl, chosen, best, inc.label, costs, prim, ids)
        if tbl.attrs.get("answer_check"):
            reason += f" | 답변 확인: {tbl.attrs['answer_check']}"
        self.log(f"  → {chosen} ({reason})")
        for k, df in per.items():
            self.raw.append(df.reset_index().assign(stage=st.name, candidate=k))
        self.results.append(StageResult(st.name, st.title, chosen, inc.label, best, changed, tbl, reason, freq, cv,
                                        len(P_dec)))
        return new_cfg

    def _answer_check(self, st, cfg, cands, chosen, inc, ids):
        """검색 지표로 바꾸기로 한 값을 판정 문항의 답변 점수(LLM 채점 없음)로 확인한다.
        파싱·청킹이 바뀌면 LLM이 받는 근거의 모양(예: 표의 행 구조)이 달라지는데, 검색 지표만으로는 이를 못 본다."""
        qmap = {q["id"]: q for q in self.qa}
        sub = [qmap[i] for i in (ids or list(qmap)) if i in qmap and not qmap[i].get("regex")]
        name = f"check:{st.name}:{len(sub)}"
        try:
            res = {lab: self.evaluate(cfg.replace(**next(c for c in cands if c.label == lab).changes), "answer",
                                      qa=sub, qa_name=name)["answer_score"] for lab in (inc, chosen)}
        except Exception as e:
            return chosen, f"확인 실패({type(e).__name__})로 검색 기준 결정 유지"
        A = pd.DataFrame(res).dropna()
        d = (A[chosen] - A[inc]).to_numpy()
        lo, hi = bootstrap_ci(d, self.n_boot, self.seed)
        p = signflip_p(d, 5000, self.seed)
        msg = f"답변 점수 {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] ({len(d)}문항)"
        if (hi < 0 and p < 0.05) or d.mean() < -0.02:
            return inc, msg + " → 답변 점수가 떨어져(평균 −0.02 초과 또는 확실한 하락) 현재 값으로 되돌림"
        return chosen, msg + " → 문제 없음"

    @staticmethod
    def _reason(st, tbl, chosen, best, inc, costs, prim, ids):
        name = {"mrr@10": "MRR@10", "answer_score": "답변 점수"}.get(prim, prim)
        scope = f"판정 문항 {len(ids)}개" if ids is not None else "전체 문항"
        r, b, i = tbl.loc[chosen], tbl.loc[best], tbl.loc[inc]
        ci = lambda x: f"{x['delta']:+.3f} [{x['ci_lo']:+.3f}, {x['ci_hi']:+.3f}]"
        guard_fail = [c[:-3] for c in tbl.columns if c.endswith("_ok") and not i[c]]
        if chosen == inc:
            if best == inc:
                return f"현재 값이 {name} 최고({r['mean']:.3f}) → 유지 ({scope})"
            if not i["equivalent"] or tbl.attrs.get("reverted"):
                return (f"검색 기준으로는 [{best}]가 확실히 높았으나({name} {ci(b)}, 보정 p={i['p_vs_best_holm']:.3f}) "
                        f"답변 확인에서 되돌려 현재 값 유지 ({scope})")
            return (f"최고 후보 [{best}]가 {name} {ci(b)}만큼 높지만 확실한 차이 아님"
                    f"(보정 p={i['p_vs_best_holm']:.3f}) → 현재 값 유지 ({scope})")
        if not i["equivalent"]:
            return (f"현재 값이 최고 후보보다 확실히 낮음(보정 p={i['p_vs_best_holm']:.3f}) → [{chosen}] 채택, "
                    f"{name} {ci(r)} ({scope})")
        if guard_fail:
            return (f"주 지표 차이는 확실하지 않으나 현재 값의 보조 지표({', '.join(guard_fail)})가 확실히 낮음 → "
                    f"[{chosen}] 채택 ({scope})")
        return (f"최고 후보 [{best}]와 확실한 차이가 없고 비용이 더 낮음({costs.get(chosen, 0):.3g} vs 현재 "
                f"{costs.get(inc, 0):.3g}) → [{chosen}] 채택, 현재 값 대비 {name} {ci(r)} ({scope})")

    # ---------- 보고 ----------
    def decisions(self):
        out = []
        for r in self.results:
            out.append({"stage": r.stage, "title": r.title, "chosen": r.chosen, "incumbent": r.incumbent, "best": r.best,
                        "changed": r.changed, "reason": r.reason, "n_questions": r.n_questions,
                        "selected_freq": round(r.frequency.get(r.chosen, np.nan), 3) if r.frequency else None,
                        "cv": {k: round(v, 4) for k, v in r.cv.items()} if r.cv else {}, "skipped": r.skipped})
        return out

    def decision_table(self):
        rows = []
        for r in self.results:
            rows.append({"단계": r.title, "후보 수": len(r.table) if len(r.table) else 0, "현재 값": r.incumbent,
                         "선택": r.chosen, "평균 최고": r.best,
                         "선택 안정성": r.frequency.get(r.chosen, np.nan) if r.frequency else np.nan,
                         "반분 일치율": r.cv.get("split_agreement", np.nan) if r.cv else np.nan,
                         "이득(같은 문항)": r.cv.get("in_sample_gain", np.nan) if r.cv else np.nan,
                         "이득(다른 문항)": r.cv.get("held_out_gain", np.nan) if r.cv else np.nan,
                         "근거": r.reason})
        return pd.DataFrame(rows).set_index("단계")

    def stage_table(self, name):
        r = next(x for x in self.results if x.stage == name)
        t = r.table.copy()
        if not len(t):
            return t
        t["ci_vs_current"] = [f"[{a:+.3f}, {b:+.3f}]" if np.isfinite(a) else "" for a, b in zip(t["ci_lo"], t["ci_hi"])]
        t["선택"] = ["✓" if i == r.chosen else "" for i in t.index]
        keep = ["mean", "all_mean", "delta", "ci_vs_current", "p", "p_holm", "win", "loss", "p_vs_best_holm",
                "equivalent", "noninferior", "cost", "cost_tier", "selected_freq", "선택"]
        keep += [c for c in t.columns if c.split("·")[0] in self.guards or c.split("·")[0] in self.answer_guards]
        keep += [c for c in t.columns if c.endswith("_ok")]
        return t[[c for c in keep if c in t.columns]].round(4)

    def changed(self):
        out = {}
        for k in self.final.tunables():
            a, b = getattr(self.base, k), getattr(self.final, k)
            if a != b:
                out[k] = [a, b]
        return out

    def revert_to_base(self, why):
        """보류 세트 검증 등에서 문제가 보이면 기본 설정으로 되돌린다(결정 기록에도 남김)."""
        self.final = self.base
        self.reverted = why
        self.log(f"기본 설정으로 되돌림: {why}")

    def save(self, extra=None):
        payload = {"changed": self.changed(), "stats": self.stats, "reverted": getattr(self, "reverted", None),
                   "note": "보류 세트 검증은 검색 지표만 대상(답변 단계 결정은 원래 질문으로만 검증)", **(extra or {})}
        return self.final.save_tuned(self.decisions(), extra=payload)


def compare_configs(tuner, configs, qa, qa_name, kind="retrieval"):
    """설정 여러 개를 같은 문항으로 평가해 문항별 표를 합친다(config 열 = 이름)."""
    out = []
    for name, cfg in configs.items():
        df = tuner.evaluate(cfg, kind, qa=qa, qa_name=qa_name).reset_index()
        df["config"] = name
        out.append(df)
    return pd.concat(out, ignore_index=True)
