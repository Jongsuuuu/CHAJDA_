"""리트리버와 RRF·리랭커"""
import re
import threading
import time
from collections import defaultdict

try:  # 사용자 정규식은 시간 제한을 걸 수 있는 regex 패키지로 실행 (없으면 표준 re)
    import regex as _regex
except ImportError:  # pragma: no cover
    _regex = None

import numpy as np

from .text import get_tokenizer, jamo, kiwi_tokens_batch, terms

INDEX_FORMAT = 2


# ---------- BM25 ----------
class BM25:
    def __init__(self, texts, tokenizer="kiwi"):
        from rank_bm25 import BM25Okapi
        self.tok = get_tokenizer(tokenizer)
        docs = kiwi_tokens_batch(texts) if tokenizer == "kiwi" else [self.tok(t) for t in texts]
        self.bm25 = BM25Okapi([d or ["_"] for d in docs])
        self.name = f"bm25-{tokenizer}"

    def search(self, query, k):
        q = self.tok(query)
        if not q:
            return []
        s = self.bm25.get_scores(q)
        idx = np.argsort(-s, kind="stable")[:k]
        return [(int(i), float(s[i])) for i in idx if s[i] > 0]


# ---------- Dense ----------
class Dense:
    def __init__(self, texts, embedder, vectors=None):
        import faiss
        self.embedder = embedder
        vecs = vectors if vectors is not None else embedder.encode(texts, kind="passage")
        self.index = faiss.IndexFlatIP(vecs.shape[1])
        self.index.add(np.ascontiguousarray(vecs, dtype=np.float32))
        self.vectors = vecs
        self.name = f"dense-{embedder.name.split('/')[-1]}"

    def search(self, query, k):
        q = self.embedder.encode([query], kind="query")
        s, i = self.index.search(np.ascontiguousarray(q, dtype=np.float32), min(k, self.index.ntotal))
        return [(int(a), float(b)) for a, b in zip(i[0], s[0]) if a >= 0]


# ---------- Fuzzy ----------
def _is_predicate(word):
    try:
        from .text import _kiwi
        return any(tk.tag in ("VV", "VA", "XSV", "XSA", "EC", "EF", "ETM") for tk in _kiwi().tokenize(word))
    except Exception:
        return False


class Fuzzy:
    _JOSA = re.compile(r"(에서|에게|으로|까지|부터|처럼|보다|이랑|하고|이야|은|는|이|가|을|를|에|의|로|와|과|도|만|랑|야|요)$")

    def __init__(self, texts, mode="jamo", threshold=80):
        self.mode, self.threshold = mode, threshold
        self.post = defaultdict(set)
        for i, t in enumerate(texts):
            for w in sorted(set(terms(t))):
                if len(w) >= 2:
                    self.post[w.lower()].add(i)
        self.vocab = sorted(self.post)
        self.keys = [self._norm(w) for w in self.vocab]
        self.stems = [self._stem(w) for w in self.vocab]
        self.name = f"fuzzy-{mode}"

    def _norm(self, w):
        return jamo(w.lower()) if self.mode == "jamo" else w.lower()

    def _stem(self, w):
        w = w.lower()
        return self._JOSA.sub("", w) if re.search(r"[가-힣]$", w) else w

    def search(self, query, k):
        from rapidfuzz import fuzz, process
        scores = defaultdict(float)
        for qt in sorted({w for w in terms(query) if len(w) >= 2}):
            best = {}
            for _, sc, j in process.extract(self._norm(qt), self.keys, scorer=fuzz.ratio,
                                            score_cutoff=self.threshold, limit=8):
                for doc in sorted(self.post[self.vocab[j]]):
                    best[doc] = max(best.get(doc, 0.0), sc / 100)
            for doc, sc in best.items():
                scores[doc] += sc
        return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k]

    def suggest(self, query, allowed=None, min_score=85):
        from rapidfuzz import fuzz, process
        if allowed is None:
            sel = range(len(self.vocab))
        else:
            allowed = set(allowed)
            sel = [j for j, w in enumerate(self.vocab) if not self.post[w].isdisjoint(allowed)]
        vocab = [self.vocab[j] for j in sel]
        keys = [self.keys[j] for j in sel]
        known, stems = set(vocab), {self.stems[j] for j in sel}
        out = []
        for qt in dict.fromkeys(w for w in terms(query) if not w.isdigit()):
            st = self._stem(qt)
            if len(st) < 3 or qt.lower() in known or st in stems or _is_predicate(qt):
                continue
            best = process.extractOne(self._norm(st), keys, scorer=fuzz.ratio, score_cutoff=min_score)
            if not best:
                continue
            cand = self._stem(vocab[best[2]])
            if cand != st and not cand.startswith(st) and not st.startswith(cand) and len(cand) >= 3 and (st, cand) not in out:
                out.append((st, cand))
        return out


# ---------- Regex ----------
REGEX_TIMEOUT_SEC = 2.0
HIGHLIGHT_TIMEOUT_SEC = 0.2


class UserPattern:
    """사용자 정규식을 regex 패키지로 실행하는 래퍼(하이라이트·근거 위치용). 한 번 시간 초과되면 이후 호출은 건너뜀."""

    def __init__(self, pat, timeout):
        self.pat, self.timeout, self.dead = pat, timeout, False

    def _call(self, fn, *a):
        if self.dead:
            return None
        try:
            return fn(*a, timeout=self.timeout) if _regex is not None else fn(*a)
        except TimeoutError:
            self.dead = True
            return None

    def search(self, text):
        return self._call(self.pat.search, text)

    def finditer(self, text):
        return self._call(lambda t, **kw: list(self.pat.finditer(t, **kw)), text) or []


def compile_user(pattern, timeout=HIGHLIGHT_TIMEOUT_SEC):
    try:
        return UserPattern((_regex or re).compile(pattern), timeout)
    except Exception:
        return None


class Regex:
    def __init__(self, texts, skip=None, timeout=REGEX_TIMEOUT_SEC):
        self.texts = list(texts)
        self.skip = [int(x or 0) for x in skip] if skip is not None else [0] * len(self.texts)
        self.timeout = timeout
        self._state = threading.local()
        self.name = "regex"

    @property
    def timed_out(self):
        """같은 스레드에서 마지막으로 실행한 search/matches가 시간 초과였는지 (스레드별로 따로 기록)."""
        return getattr(self._state, "timed_out", False)

    @timed_out.setter
    def timed_out(self, v):
        self._state.timed_out = v

    @staticmethod
    def _compile(query):
        try:
            return (_regex or re).compile(query)
        except Exception:
            return None

    def _found(self, pat, i, deadline):
        s = self.skip[i]
        if _regex is None:
            it = pat.finditer(self.texts[i])
        else:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError
            it = pat.finditer(self.texts[i], timeout=left)
        return [m for m in it if m.start() >= s and m.group(0)]

    def search(self, query, k):
        """청크별 매칭 수를 반환. 시간 제한(전체 검색 기준)을 넘기면 그때까지 찾은 결과만 돌려주고 timed_out을 표시."""
        self.timed_out = False
        pat = self._compile(query)
        if pat is None:
            return []
        deadline = time.monotonic() + self.timeout
        hits = []
        try:
            for i in range(len(self.texts)):
                n = len(self._found(pat, i, deadline))
                if n:
                    hits.append((i, float(n)))
        except TimeoutError:
            self.timed_out = True
        return sorted(hits, key=lambda x: (-x[1], x[0]))[:k]

    def matches(self, query, idx, limit=500):
        self.timed_out = False
        pat = self._compile(query)
        if pat is None:
            return [], 0
        out, total = [], 0
        deadline = time.monotonic() + self.timeout
        try:
            for i in idx:
                for m in self._found(pat, i, deadline):
                    total += 1
                    if len(out) < limit:
                        out.append((i, m.group(0)))
        except TimeoutError:
            self.timed_out = True
        return out, total


# ---------- RRF ----------
def rrf(results, weights=None, k=60):
    fused = defaultdict(float)
    for name, hits in results.items():
        w = (weights or {}).get(name, 1.0)
        for rank, (i, _) in enumerate(hits, 1):
            fused[i] += w / (k + rank)
    return sorted(fused.items(), key=lambda x: (-x[1], x[0]))


# ---------- 리랭커 ----------
class Reranker:
    """교차 인코더 리랭커. (질의, 본문) 점수를 메모리에 기억해, 후보 수·RRF k만 바꾼 실험에서 같은 쌍을 다시 계산하지 않는다."""

    def __init__(self, model_name, device=None, max_length=512, batch_size=32, memo_size=200_000):
        self.batch_size = batch_size
        self.lock = threading.Lock()
        self.memo, self.memo_size, self.pairs_scored = {}, memo_size, 0
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name, device=device, max_length=max_length)
        if device == "cuda":
            try:
                self.model.model.half()
            except Exception as e:
                print(f"리랭커 fp16 전환 실패, fp32로 진행: {type(e).__name__}")
        self.name = model_name.split("/")[-1]

    def score(self, query, passages):
        keys = [(query, p) for p in passages]
        with self.lock:
            todo = list(dict.fromkeys(k for k in keys if k not in self.memo))
            fresh = {}
            if todo:
                s = self.model.predict(todo, batch_size=self.batch_size, show_progress_bar=False)
                self.pairs_scored += len(todo)
                fresh = {k: float(v) for k, v in zip(todo, np.asarray(s).ravel())}
            out = np.array([fresh[k] if k in fresh else self.memo[k] for k in keys], dtype=np.float32)
            if len(self.memo) + len(fresh) > self.memo_size:  # 결과를 만든 뒤에 비운다(비운 직후 조회해 KeyError 나지 않도록)
                self.memo.clear()
            self.memo.update(fresh)
            return out

    def rerank(self, query, idx, texts, k):
        if not idx:
            return []
        s = self.score(query, [texts[i] for i in idx])
        order = np.argsort(-s, kind="stable")[:k]
        return [(idx[j], float(s[j])) for j in order]
