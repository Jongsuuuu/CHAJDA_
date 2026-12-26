"""근거 위치 계산"""
import re

from .retrievers import compile_user
from .text import quote_norm as _norm


def _cells(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _is_sep(line):
    return bool(re.fullmatch(r"\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?", line.strip()))


def place_label(loc, heading, ocr=False):
    loc, heading = (loc or "").strip(), (heading or "").strip()
    m = re.fullmatch(r"p\.(\d+)", loc)
    if m:
        s = f"{m.group(1)}페이지"
    elif (m := re.fullmatch(r"slide (\d+)", loc)):
        s = f"{m.group(1)}번 슬라이드"
    elif (m := re.fullmatch(r"sheet '(.+)'", loc)):
        s = f"'{m.group(1)}' 시트"
    elif (m := re.fullmatch(r"(\w+)\[(\d+)\]", loc)):
        s = f"{m.group(1)} {int(m.group(2)) + 1}번째 항목"
    elif loc == "image":
        s = "이미지"
    elif loc and loc != "root":
        s = loc
    else:
        s = ""
    if heading and heading not in s:
        s = f"{s} '{heading}'".strip() if s else f"'{heading}' 항목"
    s = s or "본문"
    return f"{s} (OCR)" if ocr else s


class DocIndex:
    def __init__(self, chunks):
        self.blocks, self.spans = {}, {}
        cols = ["chunk_id", "doc_id", "seq", "body", "loc", "heading", "kind", "ocr", "ov"]
        df = chunks[[c for c in cols if c in chunks]].copy()
        for c in ("loc", "heading", "kind"):
            if c not in df:
                df[c] = ""
            df[c] = df[c].fillna("")
        if "ocr" not in df:
            df["ocr"] = False
        if "ov" not in df:
            df["ov"] = -1
        order = ["doc_id", "seq"] if "seq" in df else ["chunk_id"]
        for doc_id, g in df.sort_values(order, kind="stable").groupby("doc_id", sort=False):
            blocks, prev_key, prev_body = [], None, ""
            for r in g.itertuples(index=False):
                key = (r.loc or "", r.heading or "", r.kind or "text")
                body = r.body or ""
                ov0 = int(r.ov) if r.ov == r.ov else -1
                new_table = key[2] == "table" and key == prev_key and ov0 == 0 and blocks[-1]["header"] is not None
                if key != prev_key or new_table:
                    blocks.append({"label": place_label(r.loc, r.heading, bool(r.ocr)), "kind": key[2],
                                   "caption": "", "header": None, "lines": []})
                    prev_key, prev_body = key, ""
                b = blocks[-1]
                if key[2] == "table":
                    start, n_new = self._add_table(b, body)
                    self.spans[r.chunk_id] = (doc_id, len(blocks) - 1, start, start + n_new)
                else:
                    ov = int(r.ov) if r.ov == r.ov else -1
                    k = ov if 0 < ov <= len(body) and prev_body else (0 if ov == 0 else self._overlap(prev_body, body))
                    ov_lines = sum(1 for ln in body[:k].split("\n") if ln.strip())
                    new = [ln for ln in body[k:].split("\n") if ln.strip()]
                    start = max(0, len(b["lines"]) - ov_lines)
                    b["lines"] += new
                    self.spans[r.chunk_id] = (doc_id, len(blocks) - 1, start, len(b["lines"]))
                prev_body = body
            self.blocks[doc_id] = blocks

    @staticmethod
    def _overlap(prev, body, limit=200):
        for k in range(min(len(prev), len(body) - 1, limit), 0, -1):
            if body[k] == "\n" and prev.endswith(body[:k]):
                return k
        return 0

    @staticmethod
    def _add_table(b, body):
        lines = [ln for ln in body.split("\n") if ln.strip()]
        i = next((n for n, ln in enumerate(lines) if ln.lstrip().startswith("|")), len(lines))
        caption, tbl = " ".join(lines[:i]), lines[i:]
        header = _cells(tbl[0]) if tbl else []
        rows = [ln for ln in tbl[1:] if not _is_sep(ln)]
        if b["header"] is None:
            b["header"], b["caption"] = header, caption
        start = len(b["lines"])
        b["lines"] += rows
        return start, len(rows)

    # ---------- 근거 줄 찾기 ----------
    def locate(self, chunk_id, quotes=(), words=(), pattern=None):
        if chunk_id not in self.spans:
            return None
        doc_id, bno, s, e = self.spans[chunk_id]
        block = self.blocks[doc_id][bno]
        lines = block["lines"]
        rng = list(range(s, max(e, s + 1))) if lines else []
        hit = set()
        for q in quotes:
            hit |= self._quote_lines(lines, rng, q)
        if not hit and pattern:
            rx = compile_user(pattern)
            if rx is not None:
                hit = {i for i in rng if rx.search(lines[i])}
        if not hit and words:
            score = {i: sum(w.lower() in lines[i].lower() for w in words) for i in rng}
            best = max(score.values(), default=0)
            if best:
                hit = {min(i for i in rng if score[i] == best)}
        if not hit and rng:
            hit = {rng[0]}
        hit = sorted(hit)
        a, b = (hit[0] + 1, hit[-1] + 1) if hit else (1, 1)
        unit = "행" if block["kind"] == "table" else "번째 줄"
        span = f"{a}" if a == b else f"{a}~{b}"
        part = f"표 {span}행" if block["kind"] == "table" else f"{span}{unit}"
        return {"doc_id": doc_id, "block": bno, "label": block["label"], "kind": block["kind"],
                "lines": hit, "where": part if block["label"] == "본문" and block["kind"] == "table"
                else (f"본문 {part}" if block["label"] == "본문" else f"{block['label']} · {part}")}

    @staticmethod
    def _quote_lines(lines, rng, quote):
        if not rng:
            return set()
        norms = [_norm(lines[i]) for i in rng]
        joined, starts, pos = "".join(norms), [], 0
        for n in norms:
            starts.append(pos)
            pos += len(n)
        out, cur = set(), 0
        for frag in (_norm(f) for f in re.split(r"…|\.{3,}", quote or "")):
            if len(frag) < 4:
                continue
            i = joined.find(frag, cur)
            if i < 0:
                return set()
            j = i + len(frag)
            out |= {rng[k] for k, st in enumerate(starts) if st < j and st + len(norms[k]) > i}
            cur = j
        return out

    def window(self, doc_id, block_no, lines, pad=6):
        b = self.blocks[doc_id][block_no]
        lo = max(0, min(lines) - pad) if lines else 0
        hi = min(len(b["lines"]), (max(lines) + pad + 1) if lines else pad * 2)
        return b, lo, hi
