"""적재와 증분 동기화

저장 파일(artifacts/)
- manifest.json   파일별 md5·크기·수정 시각·상태, 파싱 설정 키, 청킹 설정 키
- sections.parquet 파싱 결과(문서별 section 목록). 청킹 설정만 바뀌면 다시 파싱하지 않고 이것으로 다시 청킹한다.
- chunks.parquet  검색 단위
- docs.parquet    문서별 요약(상태·오류·청크 수)

견고성
- 세 parquet와 manifest는 임시 파일에 쓴 뒤 교체(os.replace)해서, 쓰는 도중 끊겨도 반쯤 쓴 파일이 남지 않는다.
- 읽다가 깨진 파일을 만나면 그 파일을 .corrupt.<시각>으로 옮기고 전체 재처리로 넘어간다(force 여부와 무관).
- manifest와 chunks가 서로 맞지 않으면(예: 청크가 사라진 문서) 그 문서만 다시 처리한다.
"""
import hashlib
import json
import os
import threading
import time
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .chunking import chunk_doc
from .parsers import IMAGE_EXT, PARSER_VERSION, SUPPORTED, parse_file

SCHEMA_VERSION = 3
DOC_COLS = ("doc_id", "file_name", "folder", "dept", "ext", "status", "error", "parse_sec")


def md5_file(path, block=1 << 16):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def nfc(s):
    return unicodedata.normalize("NFC", s)


def list_files(data_dir):
    data_dir = Path(data_dir)
    return sorted(p for p in data_dir.rglob("*")
                  if p.is_file() and p.suffix.lower() in SUPPORTED and not p.name.startswith((".", "~$")))


def resolve(data_dir, doc_id):
    p = Path(data_dir) / doc_id
    if p.exists():
        return p
    key = nfc(doc_id)
    for f in list_files(data_dir):
        if nfc(f.relative_to(data_dir).as_posix()) == key:
            return f
    raise FileNotFoundError(doc_id)


def resolve_dir(data_dir, name):
    key = nfc(name)
    for d in Path(data_dir).iterdir():
        if d.is_dir() and nfc(d.name) == key:
            return d
    raise FileNotFoundError(name)


# ---------- 설정 키 ----------
def parse_key(cfg, ocr=None):
    """파싱 결과를 바꾸는 설정. 바뀌면 모든 파일을 다시 파싱한다."""
    ocr_sig = ocr.signature() if (cfg.ocr_enabled and ocr is not None and hasattr(ocr, "signature")) else None
    return json.dumps([SCHEMA_VERSION, PARSER_VERSION, cfg.pdf_table_mode, bool(cfg.ocr_enabled and ocr is not None),
                       ocr_sig, cfg.ocr_layout if ocr_sig else None, cfg.scan_min_chars, list(cfg.csv_encodings),
                       cfg.xlsx_max_rows], ensure_ascii=False)


def file_parse_key(cfg, ocr, ext):
    """파일 형식별로 실제로 영향을 주는 설정만 담은 키(메모리 파싱 캐시용).
    예: OCR 줄 조립 방식을 바꿔도 DOCX·XLSX는 다시 파싱하지 않는다."""
    ext = ext.lower()
    uses_ocr = ext == ".pdf" or ext in IMAGE_EXT
    ocr_sig = ocr.signature() if (uses_ocr and cfg.ocr_enabled and ocr is not None and hasattr(ocr, "signature")) else None
    return json.dumps([SCHEMA_VERSION, PARSER_VERSION, ext, cfg.pdf_table_mode if ext == ".pdf" else None,
                       bool(uses_ocr and cfg.ocr_enabled and ocr is not None), ocr_sig, cfg.ocr_layout if ocr_sig else None,
                       cfg.scan_min_chars if ext == ".pdf" else None, list(cfg.csv_encodings),
                       cfg.xlsx_max_rows if ext in (".xlsx", ".xlsm") else None], ensure_ascii=False)


def chunk_key(cfg):
    """청킹 결과만 바꾸는 설정. 바뀌면 저장된 파싱 결과로 다시 청킹한다(파싱·OCR 생략)."""
    return json.dumps([cfg.chunk_mode, cfg.chunk_chars, cfg.chunk_overlap, cfg.table_rows_per_chunk, cfg.chunk_prefix])


# ---------- 파싱 ----------
_PARSE_CACHE = OrderedDict()
_PARSE_LOCK = threading.Lock()
_PARSE_CACHE_MAX = 4000


def _doc_record(path, data_dir):
    path, data_dir = Path(path), Path(data_dir)
    doc_id = nfc(path.relative_to(data_dir).as_posix())
    folder = nfc(path.parent.relative_to(data_dir).as_posix())
    return {"doc_id": doc_id, "file_name": nfc(path.name), "folder": folder, "dept": folder.split("/")[0],
            "ext": path.suffix.lower(), "sections": [], "meta": {}, "status": "ok", "error": "", "parse_sec": 0.0}


def parse_doc(path, data_dir, cfg, ocr=None, md5=None, use_cache=True):
    """파일 하나를 파싱한다(청킹 전). 같은 파일·같은 파싱 설정이면 메모리 캐시를 쓴다(실험에서 반복 파싱 방지)."""
    doc = _doc_record(path, data_dir)
    key = None
    if use_cache:
        md5 = md5 or md5_file(path)
        key = (doc["doc_id"], md5, file_parse_key(cfg, ocr, doc["ext"]))
        with _PARSE_LOCK:
            hit = _PARSE_CACHE.get(key)
            if hit is not None:
                _PARSE_CACHE.move_to_end(key)
                return {**doc, **json.loads(hit)}
    t0 = time.perf_counter()
    try:
        doc["sections"], doc["meta"] = parse_file(path, cfg, ocr)
        if not doc["sections"]:
            doc["status"], doc["error"] = "empty", "추출된 텍스트 없음"
    except Exception as e:  # 파서 오류는 문서 단위로 격리
        doc["status"], doc["error"] = "error", f"{type(e).__name__}: {e}"
        doc["sections"], doc["meta"] = [], {}
    doc["parse_sec"] = round(time.perf_counter() - t0, 3)
    if key is not None and doc["status"] != "error":
        payload = json.dumps({k: doc[k] for k in ("sections", "meta", "status", "error", "parse_sec")}, ensure_ascii=False)
        with _PARSE_LOCK:
            _PARSE_CACHE[key] = payload
            while len(_PARSE_CACHE) > _PARSE_CACHE_MAX:
                _PARSE_CACHE.popitem(last=False)
    return doc


def parse_one(path, data_dir, cfg, ocr=None):
    doc = parse_doc(path, data_dir, cfg, ocr)
    return doc, (chunk_doc(doc, cfg) if doc["status"] == "ok" else [])


def parse_corpus(cfg, ocr=None, files=None):
    docs, chunks = [], []
    for f in files or list_files(cfg.data_dir):
        d, c = parse_one(f, cfg.data_dir, cfg, ocr)
        docs.append(d)
        chunks += c
    return docs, sort_chunks(pd.DataFrame(chunks))


def sort_chunks(chunks):
    if not len(chunks):
        return chunks
    return chunks.sort_values(["doc_id", "seq"], kind="stable").reset_index(drop=True)


# ---------- 원자적 저장·안전한 읽기 ----------
def atomic_write_bytes(path, data):
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass
    os.replace(tmp, path)


def atomic_write_text(path, text):
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_to_parquet(df, path):
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def quarantine(path):
    """깨진 파일을 옆으로 치워 둔다(원인 확인용). 실패해도 진행."""
    path = Path(path)
    try:
        path.rename(path.with_name(f"{path.name}.corrupt.{int(time.time())}"))
    except OSError:
        try:
            path.unlink()
        except OSError:
            pass


@dataclass
class SyncReport:
    added: list = field(default_factory=list)
    modified: list = field(default_factory=list)
    deleted: list = field(default_factory=list)
    unchanged: int = 0
    failed: list = field(default_factory=list)
    n_chunks: int = 0
    seconds: float = 0.0
    full_rebuild: bool = False
    rechunked: bool = False
    recovered: list = field(default_factory=list)   # 깨져서 치운 파일
    healed: list = field(default_factory=list)      # manifest와 청크가 어긋나 다시 처리한 문서
    hashed: int = 0                                 # md5를 실제로 계산한 파일 수

    def summary(self):
        s = (f"신규 {len(self.added)} · 변경 {len(self.modified)} · 삭제 {len(self.deleted)} · "
             f"유지 {self.unchanged} · 실패 {len(self.failed)} | 청크 {self.n_chunks}개 | {self.seconds:.2f}초")
        if self.full_rebuild:
            s += " (전체 재처리)"
        elif self.rechunked:
            s += " (청킹 설정 변경: 저장된 파싱 결과로 다시 청킹)"
        if self.recovered:
            s += f" | 손상 파일 복구: {', '.join(self.recovered)}"
        if self.healed:
            s += f" | 불일치 문서 재처리 {len(self.healed)}건"
        return s


class Lakehouse:

    def __init__(self, cfg, ocr=None, use_cache=True):
        self.cfg, self.ocr, self.use_cache = cfg, ocr, use_cache  # use_cache: 메모리 파싱 캐시(시간 측정 실험에서는 끈다)
        d = cfg.artifact_dir
        self.manifest_path = d / "manifest.json"
        self.chunks_path = d / "chunks.parquet"
        self.docs_path = d / "docs.parquet"
        self.sections_path = d / "sections.parquet"
        self.corpus_version = ""

    def _settings_key(self):  # 하위 호환
        return parse_key(self.cfg, self.ocr) + chunk_key(self.cfg)

    # ---------- 읽기 ----------
    def _read_parquet(self, path, recovered):
        if not path.exists():
            return pd.DataFrame(), False
        try:
            return pd.read_parquet(path), False
        except Exception:
            quarantine(path)
            recovered.append(path.name)
            return pd.DataFrame(), True

    def load(self):
        """(manifest, chunks, docs)를 돌려준다. 깨진 파일은 치우고 빈 값으로 돌려준다(→ 재처리 대상)."""
        man, chunks, docs, _, _ = self._load_all()
        return man, chunks, docs

    def _load_all(self):
        recovered, broken = [], False
        man = {"files": {}}
        if self.manifest_path.exists():
            try:
                man = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                if not isinstance(man.get("files"), dict):
                    raise ValueError("files 항목 없음")
            except (ValueError, OSError, UnicodeDecodeError):
                quarantine(self.manifest_path)
                recovered.append(self.manifest_path.name)
                man, broken = {"files": {}}, True
        chunks, b1 = self._read_parquet(self.chunks_path, recovered)
        docs, b2 = self._read_parquet(self.docs_path, recovered)
        secs, b3 = self._read_parquet(self.sections_path, recovered)
        broken = broken or b1 or b2 or b3
        if not broken and man["files"]:
            need = {"doc_id", "chunk_id", "text", "body"}
            if len(chunks) and not need <= set(chunks.columns):
                quarantine(self.chunks_path)
                recovered.append(self.chunks_path.name)
                chunks, broken = pd.DataFrame(), True
        return man, chunks, docs, secs, (broken, recovered)

    def load_safe(self):
        """앱용: 깨졌거나 비어 있으면 sync로 복구한 뒤 (chunks, docs)를 돌려준다."""
        man, chunks, docs, _, (broken, _) = self._load_all()
        if broken or not len(chunks) or not len(docs):
            _, chunks, docs = self.sync()
        return chunks, docs

    # ---------- 동기화 ----------
    def _inconsistent(self, man, chunks, docs, secs):
        """manifest에는 정상인데 청크·파싱 결과·문서 표에 없는 문서"""
        have_chunks = chunks["doc_id"].value_counts().to_dict() if len(chunks) else {}
        have_docs = set(docs["doc_id"]) if len(docs) else set()
        have_secs = set(secs["doc_id"]) if len(secs) else set()
        bad = []
        for doc_id, info in man["files"].items():
            if info.get("status") != "ok":
                if doc_id not in have_docs:   # 빈 문서·오류 문서도 문서 표에서 사라지면 다시 처리
                    bad.append(doc_id)
                continue
            if (doc_id not in have_docs or doc_id not in have_secs
                    or have_chunks.get(doc_id, 0) != info.get("n_chunks", have_chunks.get(doc_id, 0))
                    or (info.get("n_chunks", 0) > 0 and doc_id not in have_chunks)):
                bad.append(doc_id)
        return bad

    def sync(self, force=False, retry_errors=False):
        """retry_errors=True면 파일이 바뀌지 않았어도 파싱 오류 문서를 다시 시도한다(일시적 오류 복구용)."""
        t0 = time.perf_counter()
        man, chunks, docs, secs, (broken, recovered) = self._load_all()
        rep = SyncReport(recovered=recovered)
        pkey, ckey = parse_key(self.cfg, self.ocr), chunk_key(self.cfg)
        if force or broken or man.get("parse_key") != pkey or man.get("schema") != SCHEMA_VERSION:
            man, chunks, docs, secs = {"files": {}}, pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
            rep.full_rebuild = True
        old = man["files"]

        current = {nfc(f.relative_to(self.cfg.data_dir).as_posix()): f for f in list_files(self.cfg.data_dir)}
        rep.deleted = sorted(set(old) - set(current))
        healed = set(self._inconsistent(man, chunks, docs, secs)) if not rep.full_rebuild else set()
        rep.healed = sorted(healed)
        todo = []
        for doc_id, path in current.items():
            st = path.stat()
            info = old.get(doc_id)
            # 크기·수정 시각이 같으면 md5 계산 생략. 파싱 오류 문서도 파일이 바뀌거나 force·설정 변경 때만 다시 시도
            retry = retry_errors and info is not None and info.get("status") == "error"
            if info and info.get("size") == st.st_size and info.get("mtime_ns") == st.st_mtime_ns and doc_id not in healed \
                    and not retry:
                rep.unchanged += 1
                continue
            h = md5_file(path)
            rep.hashed += 1
            if info is None:
                rep.added.append(doc_id)
                todo.append((doc_id, path, h))
            elif info["md5"] != h or doc_id in healed or retry:
                rep.modified.append(doc_id)
                todo.append((doc_id, path, h))
            else:
                info.update(size=st.st_size, mtime_ns=st.st_mtime_ns)  # 내용은 같고 시각만 바뀜
                rep.unchanged += 1

        drop = set(rep.deleted) | {d for d, _, _ in todo}
        chunks = chunks[~chunks["doc_id"].isin(drop)] if len(chunks) else chunks
        docs = docs[~docs["doc_id"].isin(drop)] if len(docs) else docs
        secs = secs[~secs["doc_id"].isin(drop)] if len(secs) else secs
        for d in rep.deleted:
            old.pop(d, None)

        # 청킹 설정만 바뀌었으면 저장된 파싱 결과로 남은 문서 전부를 다시 청킹
        if not rep.full_rebuild and man.get("chunk_key") != ckey and len(secs):
            rep.rechunked = True
            new = []
            for r in secs.itertuples(index=False):
                d = self._doc_from_row(r)
                c = chunk_doc(d, self.cfg) if d["status"] == "ok" else []
                new += c
                if d["doc_id"] in old:
                    old[d["doc_id"]]["n_chunks"] = len(c)
            chunks = pd.DataFrame(new)
            if len(docs):
                counts = chunks["doc_id"].value_counts() if len(chunks) else pd.Series(dtype=int)
                docs = docs.assign(n_chunks=docs["doc_id"].map(counts).fillna(0).astype(int))

        new_chunks, new_docs, new_secs = [], [], []
        for doc_id, path, h in todo:
            d = parse_doc(path, self.cfg.data_dir, self.cfg, self.ocr, md5=h, use_cache=self.use_cache)
            c = chunk_doc(d, self.cfg) if d["status"] == "ok" else []
            new_chunks += c
            new_docs.append({k: d[k] for k in DOC_COLS}
                            | {"n_sections": len(d["sections"]), "n_chunks": len(c), "meta": json.dumps(d["meta"], ensure_ascii=False)})
            new_secs.append({"doc_id": doc_id, "file_name": d["file_name"], "folder": d["folder"], "ext": d["ext"],
                             "status": d["status"], "sections": json.dumps(d["sections"], ensure_ascii=False),
                             "meta": json.dumps(d["meta"], ensure_ascii=False)})
            st = path.stat()
            old[doc_id] = {"md5": h, "size": st.st_size, "mtime_ns": st.st_mtime_ns, "status": d["status"], "n_chunks": len(c)}
            if d["status"] != "ok":
                rep.failed.append((doc_id, d["error"] or d["status"]))

        if new_chunks:
            chunks = pd.concat([chunks, pd.DataFrame(new_chunks)], ignore_index=True) if len(chunks) else pd.DataFrame(new_chunks)
        if new_docs:
            docs = pd.concat([docs, pd.DataFrame(new_docs)], ignore_index=True) if len(docs) else pd.DataFrame(new_docs)
        if new_secs:
            secs = pd.concat([secs, pd.DataFrame(new_secs)], ignore_index=True) if len(secs) else pd.DataFrame(new_secs)
        chunks = sort_chunks(chunks)
        docs = docs.sort_values("doc_id").reset_index(drop=True) if len(docs) else docs
        secs = secs.sort_values("doc_id").reset_index(drop=True) if len(secs) else secs

        changed = bool(todo or rep.deleted or rep.full_rebuild or rep.rechunked or rep.hashed)
        if changed or not self.manifest_path.exists():
            man = {"schema": SCHEMA_VERSION, "parse_key": pkey, "chunk_key": ckey, "files": old,
                   "corpus_version": hashlib.md5(json.dumps({k: v["md5"] for k, v in old.items()}, sort_keys=True)
                                                 .encode()).hexdigest()[:12],
                   "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")}
            # 데이터 파일을 먼저 쓰고 manifest를 마지막에 쓴다(중간에 끊기면 다음 실행에서 불일치로 감지)
            atomic_to_parquet(secs, self.sections_path)
            atomic_to_parquet(chunks, self.chunks_path)
            atomic_to_parquet(docs, self.docs_path)
            atomic_write_text(self.manifest_path, json.dumps(man, ensure_ascii=False, indent=2))
        rep.n_chunks = len(chunks)
        rep.seconds = time.perf_counter() - t0
        self.corpus_version = man.get("corpus_version", "")
        return rep, chunks, docs

    @staticmethod
    def _doc_from_row(r):
        folder = r.folder
        return {"doc_id": r.doc_id, "file_name": r.file_name, "folder": folder, "dept": folder.split("/")[0],
                "ext": r.ext, "status": r.status, "sections": json.loads(r.sections), "meta": json.loads(r.meta)}
