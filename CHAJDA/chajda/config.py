"""설정

기본값은 '관례·초기 설계값'이다. 노트북의 자동 최적화(chajda/tuning.py)가 실험으로 고른 값은
artifacts/tuned_config.json에 저장되고, Config.load()가 그 값을 기본값 위에 덮어 쓴다.
앱과 노트북은 모두 Config.load()로 설정을 읽으므로, 튜닝 결과가 그대로 서비스 구성이 된다.
"""
import copy
import json
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

DEFAULT_WEIGHTS = {
    "keyword": {"bm25": 1.0, "fuzzy": 0.6, "dense": 0.7},
    "question": {"bm25": 0.7, "dense": 1.0},
    "regex": {"regex": 1.0},
}

# 자동 최적화가 바꿀 수 있는 항목(튜닝 파일에 이 밖의 키가 있으면 무시한다)
TUNABLE = ("pdf_table_mode", "ocr_layout", "chunk_mode", "chunk_chars", "chunk_overlap", "table_rows_per_chunk", "chunk_prefix",
           "embed_model", "tokenizer", "fuzzy_mode", "rrf_k", "route_weights", "use_reranker", "candidate_k",
           "version_aware", "context_k", "prompt", "injection_guard", "router")
TUNED_SCHEMA = 2


@dataclass
class Config:
    # ---------- 경로 ----------
    root: Path = Path("/content/drive/MyDrive/CHAJDA")
    data_dir: Path = None
    artifact_dir: Path = None
    result_dir: Path = None
    eval_path: Path = None

    # ---------- OpenAI 모델 ----------
    chat_model: str = "gpt-4.1-mini"
    judge_model: str = "gpt-4.1"
    embed_model: str = "text-embedding-3-small"
    prices: dict = field(default_factory=lambda: {
        "gpt-4.1-mini": (0.40, 1.60), "gpt-4.1": (2.00, 8.00), "gpt-4.1-nano": (0.10, 0.40),
        "gpt-4o-mini": (0.15, 0.60), "text-embedding-3-small": (0.02, 0.0), "text-embedding-3-large": (0.13, 0.0),
    })

    # ---------- 로컬 모델·OCR ----------
    local_embed_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    use_reranker: bool = True
    ocr_langs: tuple = ("ko", "en")
    ocr_low_conf: float = 0.5
    ocr_layout: str = "frames"          # frames: 테두리 상자·여백 열로 단 구분 / naive: y좌표로만 줄 묶기(이전 방식)

    # ---------- 파싱 ----------
    pdf_table_mode: str = "dedup"       # off / duplicate(본문+표 중복, 이전 방식) / dedup(표 영역 본문 제외)
    ocr_enabled: bool = True
    csv_encodings: tuple = ("utf-8-sig", "utf-8", "cp949", "euc-kr")
    scan_min_chars: int = 30
    xlsx_max_rows: int = 20000

    # ---------- 청킹 ----------
    chunk_mode: str = "structure"
    chunk_chars: int = 700
    chunk_overlap: int = 100
    table_rows_per_chunk: int = 12
    chunk_prefix: bool = True           # 청크 앞에 [파일명 > 소제목 (위치) [시행일]] 붙이기

    # ---------- 검색·답변 ----------
    tokenizer: str = "kiwi"
    fuzzy_mode: str = "jamo"
    fuzzy_threshold: int = 80
    top_k: int = 10
    candidate_k: int = 30
    rrf_k: int = 60
    route_weights: dict = field(default_factory=lambda: copy.deepcopy(DEFAULT_WEIGHTS))
    context_k: int = 6
    version_aware: bool = True
    prompt: str = "full"                # full: 근거·버전·거부 규칙 전체 / basic: 최소 규칙
    injection_guard: str = "strip"
    router: str = "rule"                # rule / llm
    llm_workers: int = 6
    judge_workers: int = 3
    rerank_batch: int = 32

    # ---------- 역할별 폴더 ----------
    roles: dict = field(default_factory=lambda: {
        "전체 (관리자)": None,
        "경영지원 (재무·인사·법무)": ["경영", "재무", "인사", "법무", "총무", "보안"],
        "사업 (영업·구매·제품)": ["영업", "구매", "제품", "총무"],
        "기술·운영": ["기술", "운영", "제품", "보안", "총무"],
    })

    def __post_init__(self):
        self.root = Path(self.root)
        self.data_dir = Path(self.data_dir or self.root / "data")
        self.artifact_dir = Path(self.artifact_dir or self.root / "artifacts")
        self.result_dir = Path(self.result_dir or self.root / "results")
        self.eval_path = Path(self.eval_path or self.root / "eval" / "qa_set.jsonl")
        self.ocr_langs = tuple(self.ocr_langs)
        self.csv_encodings = tuple(self.csv_encodings)
        for d in (self.artifact_dir, self.result_dir):
            d.mkdir(parents=True, exist_ok=True)

    def replace(self, **kw):
        unknown = set(kw) - {f.name for f in fields(self)}
        if unknown:
            raise TypeError(f"알 수 없는 설정: {sorted(unknown)}")
        d = {f.name: copy.deepcopy(getattr(self, f.name)) for f in fields(self)}
        d.update(kw)
        out = Config(**d)
        out.tuned_info = getattr(self, "tuned_info", None)  # 필드가 아닌 튜닝 정보도 넘긴다
        return out

    def cost(self, model, prompt_tokens, completion_tokens=0):
        pin, pout = self.prices.get(model, (0.0, 0.0))
        return (prompt_tokens * pin + completion_tokens * pout) / 1e6

    # ---------- 튜닝 결과 ----------
    @property
    def tuned_path(self):
        return self.artifact_dir / "tuned_config.json"

    def tunables(self):
        return {k: copy.deepcopy(getattr(self, k)) for k in TUNABLE}

    def to_dict(self):
        return {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(self).items()}

    def save_tuned(self, decisions=None, extra=None, path=None):
        path = Path(path or self.tuned_path)
        payload = {"schema": TUNED_SCHEMA, "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "values": self.tunables(), "decisions": decisions or [], **(extra or {})}
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        tmp.replace(path)
        return path

    @classmethod
    def load(cls, root=None, tuned=True, **kw):
        """기본값 → (있으면) 튜닝 결과 → 인자 순서로 덮어 쓴 설정. 튜닝 파일이 깨졌거나 형식이 다르면 기본값을 쓴다."""
        cfg = cls(root=root, **kw) if root is not None else cls(**kw)
        cfg.tuned_info = None
        if tuned and cfg.tuned_path.exists():
            try:
                data = json.loads(cfg.tuned_path.read_text(encoding="utf-8"))
                if data.get("schema") == TUNED_SCHEMA:
                    vals = {k: v for k, v in data.get("values", {}).items() if k in TUNABLE and k not in kw}
                    cfg = cfg.replace(**vals)
                    cfg.tuned_info = {"saved_at": data.get("saved_at"), "changed": data.get("changed", {})}
                else:
                    print(f"튜닝 파일 형식이 달라 기본값을 씁니다: {cfg.tuned_path}")
            except (ValueError, TypeError, OSError) as e:
                print(f"튜닝 파일을 읽지 못해 기본값을 씁니다({type(e).__name__}): {cfg.tuned_path}")
        return cfg
