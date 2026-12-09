"""OCR

캐시에는 EasyOCR의 '원시 검출 결과'(글자 상자·글자·신뢰도)를 저장하고, 줄 조립은 매번 다시 한다.
그래서 줄 조립 방식(layout.py)을 바꿔도 OCR을 다시 돌릴 필요가 없다.
"""
import hashlib
import json
import threading

from .layout import assemble as layout_assemble
from .layout import assemble_naive

LAYOUTS = ("frames", "naive")


def has_gpu():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


class OCR:
    CACHE_VERSION = "raw-2"

    def __init__(self, langs=("ko", "en"), gpu=None, cache_path=None, low_conf=0.5, layout="frames"):
        if layout not in LAYOUTS:
            raise ValueError(f"layout은 {LAYOUTS} 중 하나여야 합니다: {layout!r}")
        self.langs = list(langs)
        self.gpu = has_gpu() if gpu is None else gpu
        self.low_conf = low_conf
        self.layout = layout
        self._reader = None
        self.cache_enabled = cache_path is not None
        self.lock = threading.Lock()
        self.calls = 0  # 실제로 OCR 모델을 돌린 횟수(캐시 적중 제외)
        if cache_path:
            from .llm import open_cache
            self.db = open_cache(cache_path, "CREATE TABLE IF NOT EXISTS ocr (k TEXT PRIMARY KEY, v TEXT)")

    @property
    def reader(self):
        if self._reader is None:
            import easyocr
            self._reader = easyocr.Reader(self.langs, gpu=self.gpu, verbose=False)
        return self._reader

    def signature(self):
        """적재 설정 키에 들어가는 값: 언어·신뢰도 기준이 바뀌면 다시 적재해야 한다(조립 방식은 cfg.ocr_layout)."""
        return [self.CACHE_VERSION, list(self.langs), self.low_conf]

    def raw(self, image: bytes):
        key = hashlib.sha1(b"|".join([self.CACHE_VERSION.encode(), ",".join(self.langs).encode(), image])).hexdigest()
        if self.cache_enabled:
            with self.lock:
                row = self.db.execute("SELECT v FROM ocr WHERE k=?", (key,)).fetchone()
            if row:
                try:
                    return json.loads(row[0])
                except ValueError:
                    pass
        with self.lock:  # EasyOCR Reader는 스레드 안전하지 않다
            res = self.reader.readtext(image, detail=1, paragraph=False)
            self.calls += 1
        out = [[[[float(p[0]), float(p[1])] for p in box], str(text), float(conf)] for box, text, conf in res]
        if self.cache_enabled:
            with self.lock:
                self.db.execute("INSERT OR REPLACE INTO ocr VALUES (?, ?)", (key, json.dumps(out, ensure_ascii=False)))
                self.db.commit()
        return out

    def read(self, image: bytes) -> str:
        return self.read_full(image)["text"]

    def read_full(self, image: bytes, layout=None) -> dict:
        res = self.raw(image)
        layout = layout or self.layout
        if layout not in LAYOUTS:
            raise ValueError(f"layout은 {LAYOUTS} 중 하나여야 합니다: {layout!r}")
        if layout == "naive":
            return assemble_naive(res, self.low_conf)
        return layout_assemble(res, image, self.low_conf)

    @staticmethod
    def assemble(res, low_conf=0.5, image=None):
        """하위 호환용: 원시 결과 → 텍스트"""
        return layout_assemble(res, image, low_conf)
