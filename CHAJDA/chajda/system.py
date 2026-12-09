"""설정(Config) 하나로 서비스 구성 요소를 만드는 공장 함수

노트북과 Streamlit 앱이 같은 함수를 쓰므로, 자동 최적화가 저장한 설정(tuned_config.json)이
그대로 서비스 구성이 된다.
"""
from .embedders import EmbeddingCache, make_embedder
from .llm import LLM
from .pipeline import Chajda, Searcher, load_or_build_vectors
from .retrievers import Reranker


def device_for(gpu):
    return "cuda" if gpu else None


def build_embedder(cfg, client, usage=None, gpu=False, cache=None):
    cache = cache or EmbeddingCache(cfg.artifact_dir / "emb_cache.sqlite")
    return make_embedder(cfg.embed_model, client=client, cache=cache, usage=usage, device=device_for(gpu))


def build_reranker(cfg, gpu=False, log=print):
    """GPU가 있고 설정이 켜져 있을 때만 리랭커를 만든다. 모델을 받지 못하면 리랭커 없이 진행한다."""
    if not (cfg.use_reranker and gpu):
        return None
    try:
        return Reranker(cfg.reranker_model, device="cuda", batch_size=cfg.rerank_batch)
    except Exception as e:  # 모델 다운로드 실패 등
        log(f"리랭커를 불러오지 못해 리랭커 없이 진행합니다: {type(e).__name__}: {str(e)[:120]}")
        return None


def build_searcher(cfg, chunks, embedder, reranker=None, persist=True):
    vecs, state = load_or_build_vectors(chunks, embedder, cfg, tag="main" if persist else "exp", persist=persist)
    s = Searcher(chunks, cfg, embedder, reranker if cfg.use_reranker else None, vectors=vecs,
                 cache_dir=cfg.artifact_dir if persist else None)
    s.vector_state = state
    return s


def build_app(cfg, chunks, client, usage, gpu=False, embedder=None, reranker=None, log=print):
    """(Chajda 앱, 구성 요약 dict)"""
    embedder = embedder or build_embedder(cfg, client, usage, gpu)
    if reranker is None:
        reranker = build_reranker(cfg, gpu, log)
    searcher = build_searcher(cfg, chunks, embedder, reranker)
    llm = LLM(client, cfg.chat_model, usage, cfg.artifact_dir / "llm_cache.sqlite")
    app = Chajda(cfg, searcher, llm)
    info = {"embed_model": cfg.embed_model, "reranker": getattr(searcher.reranker, "name", None),
            "reranker_wanted": cfg.use_reranker, "candidate_k": cfg.candidate_k, "rrf_k": cfg.rrf_k,
            "context_k": cfg.context_k, "chunk": f"{cfg.chunk_mode}/{cfg.chunk_chars}자/표 {cfg.table_rows_per_chunk}행",
            "router": cfg.router, "prompt": cfg.prompt, "vectors": getattr(searcher, "vector_state", "")}
    return app, info
