"""검색기와 질의응답 파이프라인"""
import hashlib
import json
import pickle
import re
import threading
import time
import unicodedata
from collections import OrderedDict

import numpy as np
import pandas as pd

from .generator import GUARDS, generate, md_escape, regex_answer, render, system_prompt
from .llm import parallel_map
from .parsers import family_key
from .retrievers import INDEX_FORMAT, BM25, Dense, Fuzzy, Regex, compile_user, rrf
from .router import (DEEPER, WEIGHTS, history_scope, llm_route, mentioned_versions, regex_of, rule_route,
                     wants_older)
from .ingest import atomic_write_bytes, atomic_write_text
from .text import kiwi_tokens, tokenizer_signature

# ---------- 정규식 안전 검사 ----------
_CLASS_OR_ESCAPE = re.compile(r"\[(?:\\.|[^\]\\])*\]|\\.")
_GROUP_QUANT = re.compile(r"\(([^()]*)\)\s*(?:[+*]|\{\d*,\d*\})")
_INNER_REPEAT = re.compile(r"[+*|]|\{\d*,\d*\}")
_UNBOUNDED = re.compile(r"[+*]|\{\d+,\}")
_BIG_BOUND = re.compile(r"\{\d*,(\d+)\}")
_ADJACENT = re.compile(r"[^\s()|+*?{}\\][+*]\??[^\s()|+*?{}\\][+*]")


def safe_regex(q):
    if not q or len(q) > 200 or re.search(r"\\[1-9]|\(\?P=|\(\?<?[=!]", q):
        return False
    if re.search(r"\[\[:|\{\s*[eids]\s*[<=]", q):  # re와 regex가 다르게 해석하는 문법
        return False
    bare = _CLASS_OR_ESCAPE.sub("x", q)
    bare = _BIG_BOUND.sub(lambda m: "+" if int(m.group(1)) > 20 else m.group(0), bare)
    if any(_INNER_REPEAT.search(m.group(1)) for m in _GROUP_QUANT.finditer(bare)):
        return False
    if re.search(r"\([^()]*\([^()]*\)[^()]*\)\s*(?:[+*]|\{\d*,\d*\})", bare):
        return False
    if _ADJACENT.search(bare):
        return False
    return len(_UNBOUNDED.findall(bare)) <= 3


# ---------- 버전 상태 ----------
def _ver_key(v):
    return tuple(int(x) for x in re.findall(r"\d+", v or "")) or (0,)


def _release_order(rows):
    rows = list(rows)
    if all(r.version for r in rows):
        key = lambda r: (_ver_key(r.version), r.effective_date or "")
    elif all(r.effective_date for r in rows):
        key = lambda r: (r.effective_date, _ver_key(r.version))
    else:
        key = lambda r: (r.effective_date or "", _ver_key(r.version))
    return sorted(rows, key=key, reverse=True)


def _doc_table(chunks):
    return chunks.drop_duplicates("doc_id")[["doc_id", "family", "effective_date", "version", "draft"]]


def final_order(chunks):
    out = {}
    for fam, g in _doc_table(chunks).groupby("family"):
        final = g[~g["draft"]]
        if len(final):
            out[fam] = [r.doc_id for r in _release_order(final.itertuples())]
    return out


def doc_status(chunks):
    status = {}
    for _, g in _doc_table(chunks).groupby("family"):
        if len(g) == 1:
            status[g["doc_id"].iloc[0]] = "single"
            continue
        rank = {r.doc_id: n for n, r in enumerate(_release_order(g[~g["draft"]].itertuples()))}
        for r in g.itertuples():
            n = rank.get(r.doc_id)
            if n is None:
                status[r.doc_id] = "draft"
            else:
                status[r.doc_id] = "current" if n == 0 else "previous" if n == 1 else "superseded"
    return status


STATUS_LABEL = {"current": "최신 확정본", "previous": "직전 버전", "superseded": "구버전", "draft": "초안"}
_VER_IN_TEXT = re.compile(r"(?<![A-Za-z\d.])v\d+\.\d+(?!\.?\d)")


# ---------- 검색기 ----------
class Searcher:
    def __init__(self, chunks: pd.DataFrame, cfg, embedder=None, reranker=None, vectors=None, cache_dir=None):
        self.cfg = cfg
        self.chunks = chunks.reset_index(drop=True).copy()
        for col, default in (("family", ""), ("draft", False), ("version", ""), ("effective_date", ""), ("loc", ""),
                             ("ocr", False), ("ocr_low", ""), ("ov", 0)):
            if col not in self.chunks:
                self.chunks[col] = default
        for col in ("version", "effective_date", "loc", "ocr_low"):
            self.chunks[col] = self.chunks[col].fillna("")
        self.chunks["ov"] = self.chunks["ov"].fillna(0).astype(int)
        if "dept" not in self.chunks:
            self.chunks["dept"] = self.chunks["folder"].map(lambda f: str(f).split("/")[0])
        name = self.chunks["doc_id"].map(lambda d: unicodedata.normalize("NFC", d))
        self.chunks["family"] = name.map(lambda d: f"{d.rsplit('/', 1)[0]}/{family_key(d.rsplit('/', 1)[-1])}" if "/" in d
                                         else family_key(d))
        self.chunks["draft"] = self.chunks["draft"].astype(bool) | name.map(lambda d: "초안" in d.rsplit("/", 1)[-1])
        self.texts = self.chunks["text"].tolist()
        self.bodies = (self.chunks["body"] if "body" in self.chunks else self.chunks["text"]).tolist()
        self.r = self._lexical(cache_dir)
        self.embedder = embedder
        if embedder is not None:
            self.r["dense"] = Dense(self.texts, embedder, vectors)
        self.reranker = reranker
        self.weights = {k: dict(v) for k, v in (getattr(cfg, "route_weights", None) or WEIGHTS).items()}
        for r, w in WEIGHTS.items():
            self.weights.setdefault(r, dict(w))
        self.rerank_routes = ("keyword", "question")
        self.status = doc_status(self.chunks)
        self.chunk_status = np.array([self.status.get(d, "single") for d in self.chunks["doc_id"]])
        self.families = self.chunks["family"].to_numpy()
        self.family_order = {f: ds for f, ds in final_order(self.chunks).items() if len(ds) > 1}
        self.doc_version = dict(zip(self.chunks["doc_id"], self.chunks["version"]))
        multi = {d for d, st in self.status.items() if st != "single"}
        self.known_versions = {self.doc_version[d] for d in multi if self.doc_version.get(d)}
        finals = {self.families[i] for i in range(len(self.texts)) if self.chunk_status[i] in ("current", "single")}
        self.no_final = np.array([f not in finals for f in self.families])
        self._cache = OrderedDict()
        self._lock = threading.Lock()

    def _lexical(self, cache_dir):
        c = self.cfg
        sig = hashlib.md5(json.dumps([INDEX_FORMAT, tokenizer_signature(c.tokenizer), c.fuzzy_mode, c.fuzzy_threshold]).encode()
                          + "\x00".join(self.texts).encode()).hexdigest()
        path = (cache_dir / f"lexical_{sig[:16]}.pkl") if cache_dir else None
        regex = Regex(self.bodies, self.chunks["ov"].tolist())
        if path is not None and path.exists():
            try:
                with open(path, "rb") as f:
                    bm25, fuzzy = pickle.load(f)
                return {"bm25": bm25, "fuzzy": fuzzy, "regex": regex}
            except Exception:
                pass
        bm25, fuzzy = BM25(self.texts, c.tokenizer), Fuzzy(self.texts, c.fuzzy_mode, c.fuzzy_threshold)
        if path is not None:
            try:
                atomic_write_bytes(path, pickle.dumps((bm25, fuzzy)))
                old = sorted(cache_dir.glob("lexical_*.pkl"), key=lambda p: p.stat().st_mtime, reverse=True)
                for p in old[4:]:  # 최근 4개만 남긴다
                    p.unlink(missing_ok=True)
            except OSError:
                pass
        return {"bm25": bm25, "fuzzy": fuzzy, "regex": regex}

    def prefetch(self, queries):
        if self.embedder is not None and hasattr(self.embedder, "cache") and queries:
            self.embedder.encode(list(dict.fromkeys(queries)), kind="query")

    # ---------- 필터 ----------
    def allowed(self, filters):
        if not filters:
            return None
        m = np.ones(len(self.texts), bool)
        if filters.get("folders"):
            m &= self.chunks["dept"].isin(filters["folders"]).to_numpy()
        if filters.get("exts"):
            m &= self.chunks["ext"].isin(filters["exts"]).to_numpy()
        if filters.get("current_only"):
            m &= np.isin(self.chunk_status, ["current", "single"]) | self.no_final
        return m

    # ---------- 버전 범위 ----------
    def scope(self, query):
        s = history_scope(query, self.known_versions)
        if s == "older":
            named = mentioned_versions(query)
            if named and not (named & self.known_versions):
                return "none"
        return s

    def visible_families(self, filters=None):
        allowed = self.allowed(filters)
        if allowed is None:
            return self.family_order
        docs = set(self.chunks.loc[allowed, "doc_id"])
        return {f: [d for d in ds if d in docs] for f, ds in self.family_order.items()
                if sum(d in docs for d in ds) > 1}

    @staticmethod
    def named_families(text, families):
        """질의·대화에 문서 묶음 이름(파일명 줄기의 2자 이상 토큰)이 나온 묶음만 고른다."""
        text = re.sub(r"\s+", "", text)
        out = []
        for f in families:
            toks = [t for t in re.split(r"[_\s]+", f.split("/")[-1]) if len(t) >= 2 and not t.isdigit()]
            if any(t in text for t in toks):
                out.append(f)
        return out

    def version_families(self, text, families, anchors):
        """이름이 나온 묶음을 우선. 이름이 없으면 질문 속 버전 번호(anchors)를 가진 묶음만 대상."""
        named = self.named_families(text, families)
        if named or not anchors:
            return named
        return [f for f in families if any(self.doc_version.get(d) in anchors for d in families[f])]

    def older_targets(self, query, anchors=None, filters=None):
        anchors = mentioned_versions(query, self.known_versions) if anchors is None else anchors
        depth = 2 if DEEPER.search(query) else 1
        out = set()
        fams = self.visible_families(filters)
        for f in self.version_families(query, fams, anchors):
            ds = fams[f]
            if anchors:
                pos = [n for n, d in enumerate(ds) if self.doc_version.get(d) in anchors]
                n = max(pos) + 1 if pos else None
            else:
                n = depth
            if n is not None and n < len(ds):
                out.add(ds[n])
        return out

    def _version_policy(self, query, hits):
        if not self.cfg.version_aware or not hits:
            return hits
        scope = self.scope(query)
        if scope == "all":
            return hits
        idx = [i for i, _ in hits]
        st = self.chunk_status
        if scope == "explicit":
            want = mentioned_versions(query, self.known_versions)
            front = [st[i] != "single" and self.chunks.at[i, "version"] in want for i in idx]
            return [h for h, f in zip(hits, front) if f] + [h for h, f in zip(hits, front) if not f]
        if scope == "older":
            targets = self.older_targets(query)
            front = [self.chunks.at[i, "doc_id"] in targets for i in idx]
            return [h for h, f in zip(hits, front) if f] + [h for h, f in zip(hits, front) if not f]
        if scope == "previous":
            fams = {self.families[i] for i in idx if st[i] in ("current", "previous")}
            demote = [st[i] == "superseded" and self.families[i] in fams for i in idx]
        else:
            fams = {self.families[i] for i in idx if st[i] == "current"}
            demote = [st[i] in ("previous", "superseded", "draft") and self.families[i] in fams for i in idx]
        return [h for h, d in zip(hits, demote) if not d] + [h for h, d in zip(hits, demote) if d]

    # ---------- 검색 ----------
    def run(self, query, method="auto", route=None, k=None, rerank=None, weights=None, filters=None, use_cache=True):
        k = k or self.cfg.top_k
        # 이전 질의의 시간 초과 표시가 남아 있으면 이번 결과를 캐시하지 못하고, 호출한 쪽도 잘못 읽는다.
        # (시간 초과된 결과는 캐시하지 않으므로 캐시 적중이면 언제나 False가 맞다)
        self.r["regex"].timed_out = False
        if not use_cache:
            return self._run(query, method, route, k, rerank, weights, filters)
        c = self.cfg
        key = json.dumps([query, method, route, k, rerank, weights, filters, c.rrf_k, c.candidate_k, c.version_aware,
                          self.weights], ensure_ascii=False, sort_keys=True)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        out = self._run(query, method, route, k, rerank, weights, filters)
        if self.r["regex"].timed_out:
            return out
        with self._lock:
            self._cache[key] = out
            while len(self._cache) > 512:
                self._cache.popitem(last=False)
        return out

    def _run(self, query, method, route, k, rerank, weights, filters):
        ck = self.cfg.candidate_k
        route = route or rule_route(query)
        pattern = regex_of(query) if route == "regex" else None
        if route == "regex" and not safe_regex(pattern):
            route, pattern = "keyword", None
        allowed = self.allowed(filters)
        pool = len(self.texts) if allowed is not None else ck

        def search(name, q):
            res = self.r[name].search(q, pool)
            return [h for h in res if allowed is None or allowed[h[0]]][:ck]

        if method in self.r:
            if method == "regex" and not safe_regex(pattern or query):
                return [], route
            hits = search(method, pattern if method == "regex" and pattern else query)
        else:
            w = weights or (self.weights[route] if method == "auto" else {"bm25": 1.0, "dense": 1.0})
            res = {n: search(n, pattern if n == "regex" else query) for n in w if n in self.r}
            hits = rrf(res, w, self.cfg.rrf_k)
            # 매칭이 없을 때만 키워드 검색으로 넘긴다. 시간 제한으로 중단된 경우는 정규식 경로를 유지해
            # 호출한 쪽이 '일부만 찾았다'고 안내하게 한다(키워드 검색 결과를 목록 답변처럼 보여 주지 않도록).
            if method == "auto" and route == "regex" and not hits and not self.r["regex"].timed_out:
                route = "keyword"
                res = {n: search(n, query) for n in self.weights["keyword"] if n in self.r}
                hits = rrf(res, self.weights["keyword"], self.cfg.rrf_k)
        use_rr = (self.reranker is not None) if rerank is None else bool(rerank and self.reranker is not None)
        if use_rr and route in self.rerank_routes and hits:
            hits = self.reranker.rerank(query, [i for i, _ in hits[:ck]], self.texts, ck)
        if method in ("auto", "hybrid"):
            hits = self._version_policy(query, hits)
        return [self._hit(i, s) for i, s in hits[:k]], route

    def _hit(self, i, score):
        row = self.chunks.iloc[i]
        return {"idx": int(i), "chunk_id": row["chunk_id"], "doc_id": row["doc_id"], "file_name": row["file_name"],
                "folder": row["folder"], "dept": row["dept"], "loc": row["loc"], "version": row["version"],
                "effective_date": row["effective_date"], "status": self.chunk_status[i],
                "version_label": STATUS_LABEL.get(self.chunk_status[i], ""),
                "ocr": bool(row["ocr"]), "ocr_low": _low_list(row["ocr_low"]),
                "text": row["text"], "body": self.bodies[i], "score": float(score)}

    # ---------- 정규식 목록 ----------
    def regex_matches(self, pattern, filters=None, limit=500, with_docs=False):
        """(일치 문자열 목록(최대 limit건), 전체 건수[, 일치한 문서 수]).
        목록은 limit건에서 자르지만 건수와 문서 수는 전체 매칭 기준으로 센다.
        청크 찾기·문자열 모으기 중 어느 쪽이든 시간 제한을 넘기면 timed_out을 남긴다."""
        rx, allowed = self.r["regex"], self.allowed(filters)
        idx = [i for i, _ in rx.search(pattern, len(rx.texts)) if allowed is None or allowed[i]]
        partial = rx.timed_out
        found, total = rx.matches(pattern, idx, limit=limit)
        rx.timed_out = partial or rx.timed_out
        pairs = [(self.chunks.at[i, "doc_id"], m) for i, m in found]
        if with_docs:
            return pairs, total, len({self.chunks.at[i, "doc_id"] for i in idx})
        return pairs, total

    # ---------- 사용자 보조 ----------
    def suggest(self, query, filters=None):
        if regex_of(query):
            return []
        allowed = self.allowed(filters)
        return self.r["fuzzy"].suggest(query, None if allowed is None else np.flatnonzero(allowed).tolist())

    def documents(self, query, hits, n=5, pattern=None):
        words = sorted({w for w in kiwi_tokens(query) + query.split() if len(w) >= 2}, key=len, reverse=True)
        out, seen = [], {}
        for h in hits:
            if h["doc_id"] in seen:
                out[seen[h["doc_id"]]]["n_chunks"] += 1
                continue
            seen[h["doc_id"]] = len(out)
            out.append({"doc_id": h["doc_id"], "folder": h["folder"], "status": h["status"],
                        "version": h["version"], "effective_date": h["effective_date"], "loc": h["loc"],
                        "snippet": highlight(h["body"], words, pattern=pattern), "n_chunks": 1})
        return out[:n]


def _low_list(v):
    try:
        return json.loads(v) if isinstance(v, str) and v else []
    except ValueError:
        return []


def role_filters(cfg, role, filters=None):
    if role and role not in (cfg.roles or {}):
        raise ValueError(f"알 수 없는 역할: {role}")
    allowed = (cfg.roles or {}).get(role) if role else None
    filters = dict(filters or {})
    if allowed is not None:
        chosen = filters.get("folders")
        filters["folders"] = [f for f in allowed if not chosen or f in chosen] or ["__없음__"]
    return filters or None


def highlight(body, words, width=90, pattern=None):
    text = " ".join(body.split())
    rx = compile_user(pattern) if pattern else (re.compile("|".join(map(re.escape, words)), re.I) if words else None)
    m = rx.search(text) if rx else None
    s = max(0, (m.start() if m else 0) - width // 2)
    snip = text[s:s + width * 2]
    parts, last = [], 0
    for mm in (rx.finditer(snip) if rx else ()):
        if not mm.group(0).strip():
            continue
        parts += [md_escape(snip[last:mm.start()], collapse=False), f"**{md_escape(mm.group(0), collapse=False)}**"]
        last = mm.end()
    parts.append(md_escape(snip[last:], collapse=False))
    return ("…" if s else "") + "".join(p for p in parts if p) + ("…" if s + width * 2 < len(text) else "")


# ---------- 벡터 ----------
def corpus_signature(chunks, embed_name):
    h = hashlib.md5()
    h.update(embed_name.encode())
    for cid, t in zip(chunks["chunk_id"], chunks["text"]):
        h.update(cid.encode()); h.update(t.encode())
    return h.hexdigest()


def load_or_build_vectors(chunks, embedder, cfg, tag="main", persist=None):
    """청크 벡터. persist=True(기본: tag='main')면 npy로 저장해 다음 실행에서 바로 읽는다.
    실험용(persist=False)은 파일을 남기지 않는다. 같은 본문은 임베딩 캐시(SQLite)가 막아 주므로 API를 다시 부르지 않는다.
    저장 파일이 깨졌거나 청크와 맞지 않으면 다시 만든다."""
    persist = (tag == "main") if persist is None else persist
    if not persist:
        return embedder.encode(chunks["text"].tolist(), kind="passage"), "built"
    sig = corpus_signature(chunks, embedder.name)
    vec_path, meta_path = cfg.artifact_dir / f"vectors_{tag}.npy", cfg.artifact_dir / f"vectors_{tag}.json"
    if vec_path.exists() and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text())
            if meta.get("sig") == sig:
                vecs = np.load(vec_path)
                if vecs.shape[0] == len(chunks) and np.isfinite(vecs).all():
                    return vecs, "loaded"
        except Exception:
            pass
    vecs = embedder.encode(chunks["text"].tolist(), kind="passage")
    import io
    buf = io.BytesIO()
    np.save(buf, vecs)
    atomic_write_bytes(vec_path, buf.getvalue())
    atomic_write_text(meta_path, json.dumps({"sig": sig, "model": embedder.name, "n": len(chunks)}))
    return vecs, "built"


# ---------- 후속 질문 재작성 ----------
REWRITE_PROMPT = """이전 대화를 참고해 마지막 질문을 혼자 읽어도 이해되는 검색 질의로 바꿔 쓰세요.
- 대명사·생략된 대상(그거, 그 문서 등)을 구체적인 이름으로 바꿉니다.
- '이전 버전', '직전 버전', '전전 버전', '그보다 더 이전 버전', '모든 버전' 같은 버전 표현은 그대로 두고, 질문에 없는 버전 번호를 추측해 넣지 않습니다.
- 이미 독립적인 질문이면 그대로 둡니다. 답을 추측해 넣지 않습니다.
JSON 출력: {"query": "..."}"""
REWRITE_SCHEMA = {"name": "rewrite", "schema": {"type": "object", "additionalProperties": False,
                                                "required": ["query"], "properties": {"query": {"type": "string"}}}}


def rewrite_query(llm, query, history):
    if not history or regex_of(query):
        return query
    convo = "\n".join(f"{'사용자' if m['role'] == 'user' else '도우미'}: {m['content'][:300]}" for m in history[-4:])
    try:
        q = llm.json([{"role": "system", "content": REWRITE_PROMPT},
                      {"role": "user", "content": f"[이전 대화]\n{convo}\n\n[마지막 질문]\n{query}"}],
                     schema=REWRITE_SCHEMA)["data"].get("query", "").strip()
        return q or query
    except Exception:
        return query


# ---------- 서비스 ----------
def system_prompt_for(cfg):
    return system_prompt(getattr(cfg, "prompt", "full"), getattr(cfg, "injection_guard", "strip") != "none")


class Chajda:
    def __init__(self, cfg, searcher, llm, router=None, system_prompt=None, method="auto", guard=None):
        self.cfg, self.searcher, self.llm, self.method = cfg, searcher, llm, method
        self.router = router or getattr(cfg, "router", "rule")
        self.system_prompt = system_prompt or system_prompt_for(cfg)
        self.guard = getattr(cfg, "injection_guard", "strip") if guard is None else guard
        if self.guard not in GUARDS:
            raise ValueError(f"guard는 {GUARDS} 중 하나여야 합니다: {self.guard!r}")
        self.history = []

    def route(self, q):
        return llm_route(q, self.llm) if self.router == "llm" else rule_route(q)

    def retrieve(self, query, filters=None, raw_query=None):
        t0 = time.perf_counter()
        hits, route = self.searcher.run(query, self.method, route=self.route(query),
                                        k=max(self.cfg.top_k, self.cfg.context_k), filters=filters)
        search_partial = self.searcher.r["regex"].timed_out
        pattern = regex_of(query) if route == "regex" else None
        out = {"route": route, "hits": hits,
               "documents": self.searcher.documents(query, hits, pattern=pattern if self.method == "auto" else None)}
        if pattern and self.method == "auto":
            out["pattern"] = pattern
            out["regex_matches"], out["regex_total"], out["regex_docs"] = self.searcher.regex_matches(
                pattern, filters, with_docs=True)
            out["regex_partial"] = search_partial or self.searcher.r["regex"].timed_out
        out["search_sec"] = time.perf_counter() - t0
        out["suggestions"] = self.searcher.suggest(raw_query or query, filters)
        return out

    def answer(self, query, retrieved, history=None):
        t0 = time.perf_counter()
        ctx = retrieved["hits"][: self.cfg.context_k]
        if "regex_matches" in retrieved:
            out = regex_answer(retrieved["regex_matches"], retrieved.get("regex_total"), retrieved.get("regex_partial", False),
                               n_docs=retrieved.get("regex_docs"))
        else:
            out = generate(self.llm, query, ctx, history, system=self.system_prompt, guard=self.guard)
        out.update(retrieved)
        out["context"] = ctx
        out["total_sec"] = retrieved["search_sec"] + time.perf_counter() - t0
        out["markdown"] = render(out)
        return out

    def target_version(self, query, history=None, base=None, filters=None):
        base = query if base is None else base
        if not wants_older(query):
            return base
        s = self.searcher
        named = mentioned_versions(query)
        anchors = named & s.known_versions
        if named and not anchors:
            return base
        last = next((m["content"] for m in reversed(history or []) if m["role"] == "assistant"), "")
        if not anchors and last:
            note = re.search(r"\(기준: ([^)]*)\)", last)
            anchors = set(_VER_IN_TEXT.findall(note.group(1) if note else last)) & s.known_versions
        order = s.visible_families(filters)
        fams = {f: ds for f, ds in order.items() if not anchors or any(s.doc_version.get(d) in anchors for d in ds)}
        text = " ".join([query, base] + [m["content"] for m in (history or [])[-4:]])
        fams = s.version_families(text, fams, anchors)
        if len(fams) != 1:
            return base
        fam, ds = fams[0], order[fams[0]]
        pos = [n for n, d in enumerate(ds) if s.doc_version.get(d) in anchors]
        n = max(pos) + 1 if pos else (2 if DEEPER.search(query) else 1)
        name = fam.split("/")[-1]
        if n < len(ds) and s.doc_version.get(ds[n]):
            return f"{base} [대상 버전: {s.doc_version[ds[n]]}]"
        oldest = s.doc_version.get(ds[-1]) or ds[-1].split("/")[-1]
        return f"{base} [대상 버전 없음: {name}의 가장 오래된 확정본은 {oldest}]"

    def version_basis(self, query, cited):
        s = self.searcher
        fam_of = dict(zip(s.chunks["doc_id"], s.chunks["family"]))
        fams = list(dict.fromkeys(f for f in (fam_of.get(d) for d in cited or []) if f in s.family_order))
        scope = s.scope(query)
        if scope == "all" or not fams:
            return []
        if scope == "explicit":
            want = mentioned_versions(query, s.known_versions)
            pick = lambda ds: [d for d in ds if s.doc_version.get(d) in want]
        elif scope == "older":
            targets = s.older_targets(query)
            pick = lambda ds: [d for d in ds if d in targets]
        else:
            n = 1 if scope == "previous" else 0
            pick = lambda ds: ds[n:n + 1]
        return [f"{f.split('/')[-1]} {s.doc_version[d]}" for f in fams for d in pick(s.family_order[f]) if s.doc_version.get(d)]

    def memory_text(self, out):
        basis = out.get("version_basis") or []
        return out.get("answer", "") + (f" (기준: {', '.join(basis)})" if basis else "")

    def ask(self, query, use_history=False, history=None, filters=None, role=None):
        filters = role_filters(self.cfg, role, filters)
        hist = history if history is not None else (self.history if use_history else None)
        search_q = rewrite_query(self.llm, query, hist) if hist else query
        if wants_older(search_q):
            search_q = self.target_version(search_q, hist, filters=filters)
        elif wants_older(query):
            search_q = self.target_version(query, hist, base=search_q, filters=filters)
        out = self.answer(search_q, self.retrieve(search_q, filters, raw_query=query), hist)
        out["query"], out["search_query"] = query, search_q
        out["version_basis"] = self.version_basis(search_q, out.get("cited"))
        if use_history and history is None:
            self.history += [{"role": "user", "content": query}, {"role": "assistant", "content": self.memory_text(out)}]
        return out

    def ask_many(self, queries, workers=None, filters=None, role=None):
        filters = role_filters(self.cfg, role, filters)
        search_qs = [self.target_version(q, filters=filters) for q in queries]
        self.searcher.prefetch(search_qs)
        retrieved = [self.retrieve(sq, filters, raw_query=q) for sq, q in zip(search_qs, queries)]
        workers = workers or self.cfg.llm_workers
        return parallel_map(lambda p: self._safe_answer(*p), list(zip(search_qs, retrieved)), workers)

    def _safe_answer(self, q, r):
        try:
            return self.answer(q, r)
        except Exception as e:
            return {"error": f"{type(e).__name__}: {str(e)[:200]}", **r}
