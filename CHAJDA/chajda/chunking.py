"""청킹"""
import json
import re

from .parsers import rows_to_markdown


def _prefix(doc, sec):
    parts = [doc["file_name"]]
    if sec.get("heading"):
        parts.append(sec["heading"])
    loc = f" ({sec['loc']})" if sec.get("loc") else ""
    meta = doc.get("meta") or {}
    tag = f" [시행일 {meta['effective_date']}]" if meta.get("effective_date") else ""
    return f"[{' > '.join(parts)}{loc}{tag}]"


def _low_in(words, body):
    hit = [w for w in dict.fromkeys(words or []) if w and w in body]
    return json.dumps(hit, ensure_ascii=False) if hit else ""


# ---------- 구조 기반 ----------
def _pack(paragraphs, size, overlap):
    chunks, cur, cur_ov = [], "", 0
    for para in paragraphs:
        while len(para) > size:
            cut = para.rfind(". ", 0, size)
            cut = cut + 1 if cut > size * 0.5 else size
            piece, para = para[:cut], para[cut:].lstrip()
            if cur:
                chunks.append((cur, cur_ov))
                cur, cur_ov = "", 0
            chunks.append((piece, 0))
        if len(cur) + len(para) + 1 > size and cur:
            chunks.append((cur, cur_ov))
            if overlap:
                tail = cur[-overlap:]
                cur, cur_ov = f"{tail}\n{para}", len(tail) + 1
            else:
                cur, cur_ov = para, 0
        else:
            cur = f"{cur}\n{para}" if cur else para
    if cur.strip():
        chunks.append((cur, cur_ov))
    return chunks


def structure_chunks(doc, cfg):
    out = []
    use_prefix = getattr(cfg, "chunk_prefix", True)
    for sec in doc["sections"]:
        pre = _prefix(doc, sec) + "\n" if use_prefix else ""
        if sec["kind"] == "table" and sec["rows"]:
            header, body = sec["rows"][0], sec["rows"][1:] or [[]]
            n = cfg.table_rows_per_chunk
            cap = f"{sec['text']}\n" if sec["text"] else ""
            for i in range(0, max(len(body), 1), n):
                md = rows_to_markdown([header] + body[i:i + n])
                head = md.split("\n", 2)
                repeat = len(cap) + len(head[0]) + len(head[1]) + 2 if len(head) > 2 else 0
                out.append({"text": f"{pre}{cap}{md}", "body": f"{cap}{md}", "ov": repeat if i else 0,
                            "loc": sec["loc"], "heading": sec["heading"], "kind": "table", "ocr": False, "ocr_low": ""})
        else:
            paras = [p.strip() for p in re.split(r"\n\s*\n|\n", sec["text"]) if p.strip()]
            for body, ov in _pack(paras, cfg.chunk_chars, cfg.chunk_overlap):
                out.append({"text": f"{pre}{body}", "body": body, "ov": ov, "loc": sec["loc"],
                            "heading": sec["heading"], "kind": "text", "ocr": sec.get("ocr", False),
                            "ocr_low": _low_in(sec.get("ocr_low"), body)})
    return out


# ---------- 고정 길이 ----------
def _recursive_split(text, size, overlap, seps=("\n\n", "\n", " ", "")):
    if len(text) <= size:
        return [(text, 0)]
    sep = next((s for s in seps if s and s in text), "")
    pieces = text.split(sep) if sep else list(text)
    chunks, cur, cur_ov = [], "", 0
    for p in pieces:
        cand = f"{cur}{sep}{p}" if cur else p
        if len(cand) <= size:
            cur = cand
            continue
        if cur:
            chunks.append((cur, cur_ov))
        if len(p) > size:
            chunks += _recursive_split(p, size, overlap, seps[seps.index(sep) + 1:] if sep in seps else ("",))
            cur, cur_ov = "", 0
        else:
            tail = cur[-overlap:] if overlap and cur else ""
            cur, cur_ov = (f"{tail}{sep}{p}", len(tail) + len(sep)) if tail else (p, 0)
    if cur:
        chunks.append((cur, cur_ov))
    return chunks


def fixed_chunks(doc, cfg, size=1000, overlap=150):
    parts = []
    for sec in doc["sections"]:
        parts.append(rows_to_markdown(sec["rows"]) if sec["kind"] == "table" and sec["rows"] else sec["text"])
    head = f"--- FILE: {doc['file_name']} ---\n" if getattr(cfg, "chunk_prefix", True) else ""
    ocr = any(s.get("ocr") for s in doc["sections"])
    low = [w for s in doc["sections"] for w in s.get("ocr_low", [])]
    out = []
    for c, ov in _recursive_split(head + "\n\n".join(parts), size, overlap):
        if not c.strip():
            continue
        cut = len(head) if c.startswith(head) else 0
        out.append({"text": c, "body": c[cut:], "ov": max(ov - cut, 0), "loc": "", "heading": "", "kind": "text",
                    "ocr": ocr, "ocr_low": _low_in(low, c)})
    return out


# ---------- 문서 → 청크 ----------
def chunk_doc(doc, cfg):
    if cfg.chunk_mode == "structure":
        raw = structure_chunks(doc, cfg)
    elif cfg.chunk_mode == "fixed":
        raw = fixed_chunks(doc, cfg, size=cfg.chunk_chars, overlap=cfg.chunk_overlap)
    else:
        raise ValueError(f"chunk_mode는 structure 또는 fixed여야 합니다: {cfg.chunk_mode!r}")
    meta = doc.get("meta") or {}
    folder = doc["folder"]
    return [{"chunk_id": f"{doc['doc_id']}#{i:04d}", "seq": i, "doc_id": doc["doc_id"], "file_name": doc["file_name"],
             "folder": folder, "dept": folder.split("/")[0], "ext": doc["ext"],
             "effective_date": meta.get("effective_date", ""), "version": meta.get("version", ""),
             "draft": bool(meta.get("draft", False)),
             "family": f"{folder}/{meta.get('family') or doc['file_name']}", **c} for i, c in enumerate(raw)]
