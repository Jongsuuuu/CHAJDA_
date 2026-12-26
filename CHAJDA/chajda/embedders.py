"""임베딩

- OpenAIEmbedder: OpenAI 임베딩 API (text-embedding-3-small/large)
- LocalEmbedder:  sentence-transformers 모델 (MiniLM, BAAI/bge-m3, multilingual-e5 등). 외부 API 없이 동작.
두 임베더 모두 같은 SQLite 캐시(모델 이름+본문 → 벡터)를 써서, 같은 본문은 다시 계산하지 않는다.
실험마다 벡터 파일을 따로 저장하지 않아도 되는 이유가 이 캐시다.
"""
import hashlib
import threading
import time

import numpy as np


class EmbeddingCache:
    def __init__(self, path):
        from .llm import open_cache
        self.db = open_cache(path, "CREATE TABLE IF NOT EXISTS emb (k TEXT PRIMARY KEY, v BLOB)")
        self.lock = threading.Lock()

    @staticmethod
    def key(model, text):
        return hashlib.sha1(f"{model}\x00{text}".encode()).hexdigest()

    def get_many(self, keys):
        out = {}
        for i in range(0, len(keys), 500):
            part = keys[i:i + 500]
            q = f"SELECT k, v FROM emb WHERE k IN ({','.join('?' * len(part))})"
            with self.lock:
                out.update({k: np.frombuffer(v, dtype=np.float32) for k, v in self.db.execute(q, part)})
        return out

    def put_many(self, items):
        with self.lock:
            self.db.executemany("INSERT OR REPLACE INTO emb VALUES (?, ?)",
                                [(k, v.astype(np.float32).tobytes()) for k, v in items])
            self.db.commit()


def _l2(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :]
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


class _Cached:
    """캐시 조회 → 빠진 것만 계산 → 캐시 저장. 하위 클래스는 _compute(texts, kind)만 구현."""
    name = ""
    cache = None
    batch = 64

    def _cache_name(self, kind):
        return self.name

    def encode(self, texts, kind="passage"):
        texts = [self._prep(t) for t in texts]
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        model_key = self._cache_name(kind)
        keys = [EmbeddingCache.key(model_key, t) for t in texts]
        hit = self.cache.get_many(list(dict.fromkeys(keys))) if self.cache else {}
        uniq, seen = [], set()
        for i, k in enumerate(keys):
            if k not in hit and k not in seen:
                seen.add(keys[i])
                uniq.append(i)
        for s in range(0, len(uniq), self.batch):
            idx = uniq[s:s + self.batch]
            vecs = self._compute([texts[j] for j in idx], kind)
            pairs = [(keys[j], np.asarray(v, dtype=np.float32)) for j, v in zip(idx, vecs)]
            hit.update(pairs)
            if self.cache:
                self.cache.put_many(pairs)
        return _l2([hit[k] for k in keys])

    def _prep(self, t):
        return t


class OpenAIEmbedder(_Cached):
    def __init__(self, client, model, cache=None, batch=96, usage=None):
        self.client, self.model, self.cache, self.batch = client, model, cache, batch
        self.usage = usage
        self.name = model
        self.max_tokens = 8191
        self.calls = 0

    def _prep(self, t):
        return t.replace("\n", " ")[:6000]

    def _compute(self, texts, kind):
        from .llm import _wait, retryable
        for attempt in range(6):
            try:
                r = self.client.embeddings.create(model=self.model, input=texts)
                self.calls += 1
                if self.usage is not None:
                    self.usage.add(self.model, r.usage.prompt_tokens, 0)
                return [d.embedding for d in sorted(r.data, key=lambda d: getattr(d, "index", 0))]
            except Exception as e:
                if not retryable(e) or attempt == 5:
                    raise
                time.sleep(_wait(e, attempt))


class LocalEmbedder(_Cached):
    """sentence-transformers 임베더. e5 계열은 'query: '/'passage: ' 접두어를 붙인다."""

    def __init__(self, model_name, device=None, cache=None, batch=32):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, device=device)
        if device == "cuda":
            try:
                self.model.half()
            except Exception:
                pass
        self.name = model_name
        self.cache, self.batch = cache, batch
        self.max_tokens = self.model.max_seq_length
        self.e5 = "e5" in model_name.lower()
        self.lock = threading.Lock()

    def _cache_name(self, kind):
        return f"{self.name}|{kind}" if self.e5 else self.name

    def _compute(self, texts, kind):
        if self.e5:
            texts = [f"{'query' if kind == 'query' else 'passage'}: {t}" for t in texts]
        with self.lock:
            return self.model.encode(texts, batch_size=self.batch, show_progress_bar=False, normalize_embeddings=True)

    def truncation_rate(self, texts):
        tok = self.model.tokenizer
        lens = [len(tok(t, add_special_tokens=True)["input_ids"]) for t in texts]
        return float(np.mean([l > self.max_tokens for l in lens])), float(np.median(lens))


def is_openai_model(name):
    return str(name).startswith("text-embedding-")


def make_embedder(name, client=None, cache=None, usage=None, device=None):
    """이름만으로 임베더를 만든다. 'text-embedding-*'는 OpenAI, 그 밖은 sentence-transformers 모델 이름."""
    if is_openai_model(name):
        if client is None:
            raise ValueError("OpenAI 임베딩에는 client가 필요합니다")
        return OpenAIEmbedder(client, name, cache, usage=usage)
    return LocalEmbedder(name, device=device, cache=cache)
