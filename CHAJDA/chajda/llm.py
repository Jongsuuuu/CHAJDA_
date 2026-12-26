"""OpenAI 호출"""
import contextlib
import contextvars
import hashlib
import json
import random
import sqlite3
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def retryable(e):
    import openai
    if isinstance(e, openai.RateLimitError):
        return "insufficient_quota" not in str(e)
    return isinstance(e, (openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError))


def _wait(e, attempt):
    h = getattr(getattr(e, "response", None), "headers", None) or {}
    try:
        ra = h.get("retry-after-ms")
        ra = float(ra) / 1000 if ra else (float(h["retry-after"]) if h.get("retry-after") else None)
    except (TypeError, ValueError):
        ra = None
    return min(ra or 2 ** attempt, 40) * (0.5 + random.random())


def open_cache(path, ddl):
    """SQLite 캐시를 연다. 깨진 파일이면 옆으로 치우고 새로 만든다(캐시는 언제든 다시 만들 수 있다)."""
    for _ in range(2):
        db = None
        try:
            db = sqlite3.connect(str(path), check_same_thread=False, timeout=30)
            db.execute(ddl)
            ok = db.execute("PRAGMA quick_check").fetchone()
            if ok and ok[0] != "ok":
                raise sqlite3.DatabaseError(ok[0])
            return db
        except sqlite3.DatabaseError:
            if db is not None:
                db.close()
            try:
                Path(path).rename(f"{path}.corrupt.{int(time.time())}")
            except OSError:
                Path(path).unlink(missing_ok=True)
    raise RuntimeError(f"캐시를 열 수 없습니다: {path}")


def parallel_map(fn, items, workers=6):
    """스레드 병렬 map. 호출한 쪽의 contextvars(세션별 사용량 추적 등)를 작업 스레드에도 넘긴다."""
    items = list(items)
    if workers <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    ctx = contextvars.copy_context()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(lambda x: ctx.copy().run(fn, x), items))


_TRACKERS = contextvars.ContextVar("chajda_usage_trackers", default=())


class Usage:
    """모델별 토큰·호출 수. track()으로 감싼 구간에서 생긴 사용량은 추가로 지정한 Usage에도 더한다.
    앱에서는 서버 전체용 Usage 하나(공유 객체에 연결)와 세션별 Usage를 따로 두고,
    질문 처리 구간을 `with server_usage.track(session_usage):`로 감싸 세션 비용을 따로 센다."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.lock = threading.Lock()
        self.tokens = defaultdict(lambda: [0, 0, 0])

    def _add_self(self, model, p, c):
        with self.lock:
            t = self.tokens[model]
            t[0] += p; t[1] += c; t[2] += 1

    def add(self, model, p, c):
        self._add_self(model, p, c)
        for tr in _TRACKERS.get():
            if tr is not self:
                tr._add_self(model, p, c)

    @contextlib.contextmanager
    def track(self, other):
        token = _TRACKERS.set(_TRACKERS.get() + (other,))
        try:
            yield other
        finally:
            _TRACKERS.reset(token)

    def total_tokens(self):
        return sum(p + c for p, c, _ in list(self.tokens.values()))

    def cost(self):
        return sum(self.cfg.cost(m, p, c) for m, (p, c, _) in list(self.tokens.items()))

    def table(self):
        import pandas as pd
        rows = [{"model": m, "calls": n, "prompt_tokens": p, "completion_tokens": c,
                 "cost_usd": round(self.cfg.cost(m, p, c), 4)} for m, (p, c, n) in list(self.tokens.items())]
        return pd.DataFrame(rows, columns=["model", "calls", "prompt_tokens", "completion_tokens", "cost_usd"])


class LLM:
    def __init__(self, client, model, usage, cache_path=None):
        self.client, self.model, self.usage = client, model, usage
        self.db, self.lock = None, threading.Lock()
        self.schema_ok = True
        if cache_path:
            self.db = open_cache(cache_path, "CREATE TABLE IF NOT EXISTS llm (k TEXT PRIMARY KEY, v TEXT)")

    def _supports_temperature(self):
        return self.model.startswith(("gpt-4", "gpt-3.5"))

    def _format(self, schema):
        if schema and self.schema_ok:
            return {"type": "json_schema", "json_schema": {"name": schema["name"], "strict": True, "schema": schema["schema"]}}
        return {"type": "json_object"}

    def json(self, messages, schema=None, use_cache=True):
        key = hashlib.sha1(json.dumps([self.model, messages, schema], ensure_ascii=False).encode()).hexdigest()
        if self.db is not None and use_cache:
            with self.lock:
                row = self.db.execute("SELECT v FROM llm WHERE k=?", (key,)).fetchone()
            if row:
                out = json.loads(row[0])
                return {**out, "data": _parse(out["content"]), "cached": True, "latency": 0.0}
        kw = {"model": self.model, "messages": messages, "response_format": self._format(schema)}
        if self._supports_temperature():
            kw.update(temperature=0, seed=7)
        r, last = None, None
        for attempt in range(10):
            try:
                t0 = time.perf_counter()
                r = self.client.chat.completions.create(**kw)
                lat = time.perf_counter() - t0
                break
            except Exception as e:
                last, msg = e, str(e).lower()
                if "temperature" in msg and "temperature" in kw:
                    kw.pop("temperature", None); kw.pop("seed", None)
                    continue
                if ("json_schema" in msg or "response_format" in msg) and kw["response_format"]["type"] == "json_schema":
                    print(f"[{self.model}] json_schema 미지원 → json_object로 전환: {str(e)[:120]}")
                    self.schema_ok = False
                    kw["response_format"] = {"type": "json_object"}
                    continue
                if not retryable(e):
                    raise
                time.sleep(_wait(e, attempt))
        if r is None:
            raise last
        u = r.usage
        self.usage.add(self.model, u.prompt_tokens, u.completion_tokens)
        ch = r.choices[0]
        refusal = getattr(ch.message, "refusal", None)
        content = ch.message.content or ""
        finish = getattr(ch, "finish_reason", None) or "stop"
        out = {"content": content, "refusal": refusal, "finish_reason": finish,
               "prompt_tokens": u.prompt_tokens, "completion_tokens": u.completion_tokens}
        if self.db is not None and content and not refusal and finish == "stop":
            with self.lock:
                self.db.execute("INSERT OR REPLACE INTO llm VALUES (?, ?)", (key, json.dumps(out, ensure_ascii=False)))
                self.db.commit()
        return {**out, "data": _parse(content), "cached": False, "latency": lat}


def _parse(content):
    try:
        d = json.loads(content)
        return d if isinstance(d, dict) else {}
    except (json.JSONDecodeError, TypeError):
        return {}
