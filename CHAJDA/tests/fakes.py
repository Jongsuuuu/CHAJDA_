"""외부 API·모델 없이 전체 흐름을 돌려 보기 위한 가짜 구성 요소 (테스트·스모크 실행 전용)"""
import hashlib
import json
import re
from types import SimpleNamespace

import numpy as np


def hash_vec(text, dim=256, seed=""):
    """글자 2·3-gram 해시 벡터: 의미는 없지만 겹치는 글자가 많을수록 가깝다(결정적)."""
    v = np.zeros(dim, dtype=np.float32)
    t = re.sub(r"\s+", " ", text.lower())
    for n in (2, 3):
        for i in range(len(t) - n + 1):
            h = int(hashlib.md5((seed + t[i:i + n]).encode()).hexdigest()[:8], 16)
            v[h % dim] += 1.0
    nrm = np.linalg.norm(v)
    return v / nrm if nrm else v


class FakeEmbedder:
    def __init__(self, name="fake-embed", dim=256):
        self.name, self.dim, self.calls = name, dim, 0
        self.max_tokens = 8191

    def encode(self, texts, kind="passage"):
        self.calls += 1
        return np.stack([hash_vec(t, self.dim, self.name) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)


class _Usage:
    def __init__(self, p, c):
        self.prompt_tokens, self.completion_tokens = p, c


def _sources(text):
    """[출처] 블록에서 (번호, 본문 첫 줄) 목록"""
    out = []
    for m in re.finditer(r"\[S(\d+)\][^\n]*\n(.*?)(?=\n\n\[S\d+\]|\n\n\[질문\]|\Z)", text, re.S):
        lines = [ln for ln in m.group(2).split("\n") if ln.strip() and not ln.startswith("|---")]
        if lines:
            out.append((int(m.group(1)), lines[0]))
    return out


class _Chat:
    def __init__(self, owner):
        self.owner = owner

    def create(self, model, messages, response_format=None, **kw):
        self.owner.chat_calls += 1
        user = messages[-1]["content"]
        system = messages[0]["content"] if messages[0]["role"] == "system" else ""
        name = (response_format or {}).get("json_schema", {}).get("name", "")
        if name == "route" or "질의를 분류" in user:
            q = user.rsplit("질의: ", 1)[-1]
            data = {"route": "keyword" if len(q.split()) <= 2 else "question"}
        elif name == "rewrite":
            data = {"query": user.rsplit("[마지막 질문]\n", 1)[-1].strip()}
        elif name == "paraphrase":
            q = user.rsplit("원문: ", 1)[-1].strip()
            data = {"paraphrase": f"{q} 좀 알려줄래요"}
        elif name == "judge" or "채점자" in system:
            data = {"reason": "가짜 채점", "correctness": 1, "faithfulness": 1, "abstained": False}
        else:
            srcs = _sources(user)
            if not srcs:
                data = {"answerable": False, "answer": "제공된 문서에서 확인할 수 없습니다.", "details": [], "citations": [],
                        "caveats": ""}
            else:
                k, line = srcs[0]
                quote = line.strip().strip("|").strip()[:40]
                data = {"answerable": True, "answer": line.strip()[:120], "details": [f"{line.strip()[:80]} [S{k}]"],
                        "citations": [{"source": f"S{k}", "quote": quote}], "caveats": ""}
        content = json.dumps(data, ensure_ascii=False)
        msg = SimpleNamespace(content=content, refusal=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")],
                               usage=_Usage(len(user) // 2, len(content) // 2))


class _Embeddings:
    def __init__(self, owner):
        self.owner = owner

    def create(self, model, input):
        self.owner.embed_calls += 1
        data = [SimpleNamespace(embedding=hash_vec(t, 256, model).tolist(), index=i) for i, t in enumerate(input)]
        return SimpleNamespace(data=data, usage=_Usage(sum(len(t) for t in input) // 2, 0))


class FakeOpenAI:
    """openai.OpenAI 대역: chat.completions.create / embeddings.create만 흉내 낸다."""

    def __init__(self, *a, **kw):
        self.chat_calls = self.embed_calls = 0
        self.chat = SimpleNamespace(completions=_Chat(self))
        self.embeddings = _Embeddings(self)
