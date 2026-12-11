"""CHAJDA.ipynb 생성 (python dev/build_notebook.py [출력 경로])"""
import hashlib
import json
import sys

cells = []


def _source(s):
    lines = s.strip().split("\n")
    return [ln + "\n" for ln in lines[:-1]] + lines[-1:]


def _cell(kind, s):
    cid = hashlib.md5(f"{len(cells)}:{s}".encode()).hexdigest()[:12]
    cell = {"cell_type": kind, "id": cid, "metadata": {}, "source": _source(s)}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    cells.append(cell)


md = lambda s: _cell("markdown", s)
code = lambda s: _cell("code", s)

md("""# 찾다 (CHAJDA)
사내 비정형 문서(PDF·스캔본·엑셀·회의록·이미지)에서 질문 유형에 맞게 검색해 최신 근거를 찾고, 원문 인용까지 확인해 답하는 한국어 RAG.

**실행 흐름**: 적재 → 평가셋 준비 → **자동 최적화**(실험으로 설정을 고르고 `artifacts/tuned_config.json`에 저장) → 튜닝된 설정으로 시스템 구성 → 검색·답변 평가 → 트러블슈팅 실험 → Streamlit 앱(같은 설정을 읽음)

처음 실행은 T4 GPU 기준 30~50분(자동 최적화·LLM 채점 포함), API 비용은 1달러 안팎입니다. 다시 실행하면 캐시 덕분에 훨씬 빠릅니다.""")

md("## 0. 런타임 확인")

code("""
import shutil, subprocess
if shutil.which("nvidia-smi"):
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip())
else:
    print("GPU 없음: 런타임 > 런타임 유형 변경 > T4 GPU 권장 (CPU로도 실행 가능, 리랭커·로컬 임베딩 후보는 건너뜀)")
""")

md("## 1. Drive 연결 및 설치")

code("""
import os
try:
    from google.colab import drive
    drive.mount("/content/drive")
    PROJECT = "/content/drive/MyDrive/CHAJDA"
except ImportError:  # 로컬 실행
    PROJECT = os.environ.get("CHAJDA_ROOT", os.getcwd())
assert os.path.isfile(f"{PROJECT}/chajda/pipeline.py"), f"{PROJECT} 에 CHAJDA 폴더가 없습니다. 내 드라이브 바로 아래에 올렸는지 확인하세요."
%cd {PROJECT}
%pip install -q -r requirements.txt
""")

md("## 2. OpenAI API 키")

code("""
import os, getpass
if not os.environ.get("OPENAI_API_KEY"):
    try:
        from google.colab import userdata
        os.environ["OPENAI_API_KEY"] = userdata.get("OPENAI_API_KEY")
    except Exception:
        os.environ["OPENAI_API_KEY"] = getpass.getpass("OPENAI_API_KEY: ")
print("API 키 설정 완료" if os.environ.get("OPENAI_API_KEY") else "API 키 없음")
""")

md("""## 3. 설정
- `RETUNE = True`: 기본값(관례·초기 설계값)에서 출발해 자동 최적화를 다시 돌립니다.
- `RETUNE = False`: 저장된 자동 최적화 결과(`artifacts/tuned_config.json`)를 그대로 씁니다(시간·비용 절약).""")

code("""
import sys, warnings, json
sys.path.insert(0, PROJECT)
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from IPython.display import display, Markdown
from openai import OpenAI

from chajda.config import Config
from chajda.ingest import Lakehouse
from chajda.ocr import OCR, has_gpu
from chajda.embedders import EmbeddingCache, make_embedder
from chajda.llm import LLM, Usage, parallel_map
from chajda.pipeline import Chajda
from chajda.system import build_app, build_reranker
from chajda.generator import md_escape
from chajda.router import rule_route, llm_route
from chajda.evaluation import (load_qa, check_gold_files, eval_retrieval, summarize, coverage, regex_eval,
                               route_accuracy, paired_table, changed_questions, eval_answers, summarize_answers,
                               judge_agreement, failure_analysis, TYPE_NAMES)
from chajda.tuning import AutoTuner, default_stages, compare_configs
from chajda import experiments as X
from chajda.report import Recorder, setup_korean_font

RETUNE = True

pd.set_option("display.max_colwidth", 80)
GPU = has_gpu()
DEVICE = "cuda" if GPU else None
base_cfg = Config.load(PROJECT, tuned=False)                 # 기본값
cfg = base_cfg if RETUNE else Config.load(PROJECT)           # 지금 쓸 설정
if not GPU:
    cfg = cfg.replace(use_reranker=False)
setup_korean_font(f"{PROJECT}/dev/fonts/NanumGothic-Regular.ttf")
rec = Recorder(cfg)

client = OpenAI(timeout=60, max_retries=2)
usage = Usage(cfg)
emb_cache = EmbeddingCache(cfg.artifact_dir / "emb_cache.sqlite")
llm = LLM(client, cfg.chat_model, usage, cfg.artifact_dir / "llm_cache.sqlite")
judge_llm = LLM(client, cfg.judge_model, usage, cfg.artifact_dir / "llm_cache.sqlite")
ocr = OCR(cfg.ocr_langs, gpu=GPU, cache_path=cfg.artifact_dir / "ocr_cache.sqlite", low_conf=cfg.ocr_low_conf)
reranker_model = None

_embedders = {}
def make_emb(name):
    \"\"\"이름 → 임베더(같은 이름은 한 번만 만든다). OpenAI·로컬 모델 모두 같은 SQLite 캐시를 쓴다.\"\"\"
    if name not in _embedders:
        _embedders[name] = make_embedder(name, client=client, cache=emb_cache, usage=usage, device=DEVICE)
    return _embedders[name]

print(f"GPU={GPU} | chat={cfg.chat_model} | judge={cfg.judge_model} | RETUNE={RETUNE}")
if not RETUNE:
    print("튜닝 설정:", getattr(cfg, "tuned_info", None) or "없음(기본값 사용)")
""")

md("## 4. 데이터 적재")

code("""
lake = Lakehouse(cfg, ocr)
report, chunks, docs = lake.sync(retry_errors=True)
print(report.summary())
for doc_id, err in report.failed:
    print("실패:", doc_id, err)
display(docs.groupby(["dept", "ext"]).agg(문서=("doc_id", "count"), 청크=("n_chunks", "sum")))
""")

md("## 5. 평가 데이터\n원래 질문(선택에 사용)과 LLM으로 바꿔 쓴 질문(선택에 쓰지 않는 보류 세트)을 준비합니다.")

code("""
qa = load_qa(cfg.eval_path)
check_gold_files(qa, docs["doc_id"])
display(pd.Series([TYPE_NAMES[q["type"]] for q in qa]).value_counts().rename("문항 수").to_frame().T)
para = X.make_paraphrase_set(qa, judge_llm, f"{PROJECT}/eval/qa_paraphrase.jsonl")
print(f"바꿔 쓴 질문 {len(para)}개")
display(pd.DataFrame(para).reindex(columns=["id", "original", "question"]).head(5))
""")

md("""## 6. 자동 최적화
파이프라인 순서(파싱 → 청킹 → 임베딩 → 어휘 검색 → 융합 → 리랭커 → 버전·라우터 → 답변)로 단계마다 후보를 비교해 하나씩 고정합니다.

**결정 규칙** (평가 문항이 적어 우연한 차이를 개선으로 착각하지 않도록)
1. 주 지표(검색 MRR@10, 답변 점수) 평균이 가장 높은 후보를 best로 둡니다.
2. 각 후보와 best의 문항별 차이에 대해 부트스트랩 95% 신뢰구간과 부호 뒤집기 순열 검정(Holm 보정)을 구해, 둘 다 '확실히 낮다'고 할 때만 탈락시킵니다.
3. 남은(동등한) 후보 중 운영 비용(토큰·청크 길이·재채점 쌍 수·API 요금·GPU 필요, 10% 안쪽 차이는 같은 등급)이 가장 낮은 것을, 같으면 현재 값을 고릅니다.
4. 보조 지표(recall@5, 2천 자 안 적중 / 인용 확인율, 인용 적중)가 확실히 떨어지는 후보는 고르지 않습니다.
5. 일부 문항만 영향 받는 단계(PDF 표, OCR, 버전, 라우트별 가중치)는 그 문항으로 판정합니다.

현재 값보다 싼 후보로 바꾸려면 '나쁘다는 증거가 없음'으로는 부족하고 **비열등**(best와의 차이 95% 구간 하한 ≥ −0.02)이어야 합니다. 문항이 적어 구간이 넓으면 현재 값을 유지합니다.

**검증**: 같은 규칙을 문항 재표본에 반복한 선택 안정성, 반분 교차검증(같은 문항 이득 vs 다른 문항 이득), 보류 세트(바꿔 쓴 질문)에서 기본 설정 vs 튜닝 설정(검색 지표). 보류 세트에서 확실히 나빠지면 기본 설정으로 되돌립니다.""")

code("""
if RETUNE:
    reranker_model = build_reranker(base_cfg, GPU)          # GPU가 없으면 None → 리랭커 단계는 건너뜀
    tuner = AutoTuner(base_cfg, qa, make_emb, ocr=ocr, reranker=reranker_model, llm=llm, gpu=GPU,
                      stages=default_stages(local_embed_candidates=("BAAI/bge-m3",)))
    tuned_cfg = tuner.run()
    print(f"평가 {tuner.stats['evaluations']}회 · 재사용 {tuner.stats['memo_hits']}회 · {tuner.stats['seconds_total']:.0f}초")
    display(rec.add("tuning_decisions", "자동 최적화 결정 기록", tuner.decision_table(),
                    raw=pd.concat(tuner.raw, ignore_index=True) if tuner.raw else None))
else:
    print("RETUNE=False: 저장된 설정 사용 →", getattr(cfg, "tuned_info", None))
""")

md("### 6-1. 단계별 비교표\n`mean`: 판정 문항 평균, `all_mean`: 전체 문항 평균, `delta·ci_vs_current`: 현재 값 대비 차이와 95% 구간, `p_vs_best_holm`: best와의 차이 검정(보정), `selected_freq`: 부트스트랩에서 이 후보가 뽑힌 비율.")

code("""
if RETUNE:
    for r in tuner.results:
        if r.skipped:
            display(Markdown(f"**{r.title}** — 건너뜀: {r.skipped}"))
            continue
        display(Markdown(f"**{r.title}** — {md_escape(r.reason)}"))
        display(rec.add(f"tune_{r.stage}", f"자동 최적화 · {r.title}", tuner.stage_table(r.stage), note=r.reason))
""")

md("### 6-2. 보류 세트 검증과 저장\n선택에 쓴 원래 질문과, 선택에 쓰지 않은 바꿔 쓴 질문 모두에서 기본 설정 대비 튜닝 설정의 차이를 봅니다. 보류 세트의 차이가 선택 편향을 뺀 실제 개선에 가깝습니다.")

code("""
if RETUNE:
    use_rr = lambda c: c if GPU else c.replace(use_reranker=False)
    configs = {"기본 설정": use_rr(base_cfg), "튜닝 설정": use_rr(tuned_cfg)}
    v_dev = compare_configs(tuner, configs, qa, "dev")
    v_ho = compare_configs(tuner, configs, para, "heldout")
    metrics = ("hit@1", "recall@5", "mrr@10", "hit@2kchars")
    hold = pd.concat({"원래 질문(선택에 사용)": paired_table(v_dev, "기본 설정", "튜닝 설정", metrics),
                      "바꿔 쓴 질문(보류)": paired_table(v_ho, "기본 설정", "튜닝 설정", metrics)})
    display(rec.add("tuning_heldout", "기본 설정 vs 튜닝 설정 (검색, 선택 문항 vs 보류 문항)", hold,
                    raw=pd.concat([v_dev.assign(set="dev"), v_ho.assign(set="heldout")], ignore_index=True)))
    ho = hold.loc["바꿔 쓴 질문(보류)"]
    if ho.loc["mrr@10", "delta"] < 0 and ho.loc["mrr@10", "p"] < 0.05:
        tuner.revert_to_base("보류 세트(바꿔 쓴 질문)에서 MRR@10이 확실히 나빠짐")
    path = tuner.save(extra={"heldout": json.loads(hold.reset_index().to_json(force_ascii=False))})
    print("저장:", path)
    print("바뀐 설정:", json.dumps(tuner.changed(), ensure_ascii=False, default=str) or "없음")
    cfg = Config.load(PROJECT)
    if not GPU:
        cfg = cfg.replace(use_reranker=False)
    rec.cfg = cfg
""")

md("## 7. 튜닝된 설정으로 시스템 구성\n파싱·청킹 설정이 바뀌었으면 다시 적재합니다(파싱 설정은 저장된 OCR 결과로 재파싱, 청킹 설정만 바뀌면 파싱 없이 재청킹).")

code("""
lake = Lakehouse(cfg, ocr)
report, chunks, docs = lake.sync()
print(report.summary())
if reranker_model is not None and cfg.use_reranker:
    reranker = reranker_model
else:
    reranker = build_reranker(cfg, GPU)
app, sys_info = build_app(cfg, chunks, client, usage, gpu=GPU, embedder=make_emb(cfg.embed_model), reranker=reranker)
searcher = app.searcher
vectors = searcher.r["dense"].vectors
embedder = searcher.embedder
reranker = searcher.reranker
display(pd.Series(sys_info, name="구성").to_frame())
""")

md("## 8. 질의응답 데모")

code("""
def show(r):
    head = f"### Q. {md_escape(r.get('query', ''))}\\n`{r['route']}` · 검색 {r['search_sec']*1000:.0f}ms"
    if r.get("search_query") and r["search_query"] != r.get("query"):
        head += f" · 검색 질의: {md_escape(r['search_query'])}"
    if r.get("suggestions"):
        head += " · 교정 제안: " + ", ".join(f"{a}→{b}" for a, b in r["suggestions"])
    docs_md = "\\n".join(f"- {md_escape(d['doc_id'])} ({d['status']}): {d['snippet']}" for d in r.get("documents", [])[:3])
    display(Markdown(head + "\\n\\n" + r.get("markdown", r.get("error", "")) + "\\n\\n**관련 문서**\\n" + docs_md))

demo = ["원격근무는 일주일에 몇 번까지 할 수 있어?", "INC-2025-0587", "전화번호가 들어간 문서 모두 찾아줘",
        "정보보완정책 비밀번호 길이", "인프라운영팀 2026년 예산은 얼마야?", "2027년 매출 목표는 얼마야?"]
for q, r in zip(demo, app.ask_many(demo)):
    show({**r, "query": q})
""")

md("### 8-1. 필터·이어서 질문하기·역할별 범위")

code("""
show(app.ask("비밀번호 규칙 알려줘", filters={"folders": ["보안"]}))
app.history = []
show(app.ask("원격근무 승인은 누구한테 받아?", use_history=True))
show(app.ask("그럼 이전 버전에서는?", use_history=True))
app.history = []
q = "인프라운영팀 2026년 예산은 얼마야?"
show({**app.ask(q, role="사업 (영업·구매·제품)"), "query": q + "  (사업 역할: 재무 폴더를 볼 수 없음)"})
""")

md("## 9. 검색 성능 (튜닝된 설정)")

md("### 9-1. 검색 방식 비교")

code("""
m_raw = X.method_exp(searcher, qa, reranker is not None)
display(rec.add("retrieval_methods", "검색 방식 비교", summarize(m_raw), raw=m_raw,
                fig_cols=["hit@1", "recall@5", "mrr@10", "ndcg@10"]))
best = "Routed Hybrid + Rerank" if reranker is not None else "Routed Hybrid"
for base in ["BM25", "Dense", "Hybrid RRF"]:
    display(Markdown(f"**{base} → {best}**"))
    display(paired_table(m_raw, base, best))
""")

md("### 9-2. 정규식 질의")

code("""
display(rec.add("regex", "정규식 질의 (문서 단위 P/R)", regex_eval(searcher, qa).round(3)))
""")

md("### 9-3. 버전 인식 검색")

code("""
t_ver, ver_order = X.version_exp(chunks, cfg, embedder, vectors, reranker, qa)
display(rec.add("version_order", "버전 충돌 문항 정렬", ver_order.reset_index().pivot_table(
    index=["id", "비교 질문"], columns="config", values="기대대로 정렬", aggfunc="first")))
display(rec.add("version_retrieval", "버전 인식 끔/켬 검색 성능", summarize(t_ver), raw=t_ver))
display(paired_table(t_ver, "버전 인식 · 끔", "버전 인식 · 켬"))
vf = X.version_followup_exp(cfg, searcher, llm)
display(rec.add("version_followup", "이어서 묻는 버전 질문", vf[["대화", "차례", "질문", "검색 질의", "기대 버전", "기준 버전",
                                                            "버전 일치", "기대 값", "답변에 기대 값"]]))
print(f"버전 일치 {vf['버전 일치'].mean():.3f} · 답변에 기대 값 {vf['답변에 기대 값'].mean():.3f} ({len(vf)}개 질문)")
""")

md("### 9-4. 구성 요소 제거 실험")

code("""
ab = X.ablation_exp(chunks, cfg, embedder, vectors, reranker, qa)
display(rec.add("ablation", "구성 요소 제거 실험", summarize(ab), raw=ab, fig_cols=["hit@1", "recall@5", "mrr@10"]))
for lab in ab["config"].unique():
    if lab in ("CHAJDA (전체)", "리랭커 없이 · CHAJDA (전체)"):
        continue
    base = "리랭커 없이 · CHAJDA (전체)" if lab.startswith("리랭커 없이 · ") else "CHAJDA (전체)"
    display(Markdown(f"**{lab} → {base}**"))
    display(paired_table(ab, lab, base))
""")

md("## 10. 라우터")

code("""
questions = [q["question"] for q in qa]
llm_routes = dict(zip(questions, parallel_map(lambda q: llm_route(q, llm), questions, cfg.llm_workers)))
gold_route = {q["question"]: q["route"] for q in qa}
r_rule, r_llm = route_accuracy(qa, rule_route), route_accuracy(qa, llm_routes.get)
route_tbl = pd.DataFrame({"규칙 기반": r_rule.groupby("gold")["correct"].mean(),
                          "LLM 기반": r_llm.groupby("gold")["correct"].mean()})
route_tbl.loc["전체"] = [r_rule["correct"].mean(), r_llm["correct"].mean()]
display(rec.add("router_labels", "라우터 라벨 일치율 (설계자 라벨 기준)", route_tbl.round(3)))
rt = pd.concat([eval_retrieval(searcher, qa, "auto", route_fn=gold_route.get, label="정답 라우트 (oracle)"),
                eval_retrieval(searcher, qa, "auto", route_fn=rule_route, label="규칙 라우터"),
                eval_retrieval(searcher, qa, "auto", route_fn=llm_routes.get, label="LLM 라우터")])
display(rec.add("router_downstream", "라우터별 검색 성능", summarize(rt, by_type=False), raw=rt))
hp = pd.concat([X.method_exp(searcher, para, reranker is not None).assign(set="바꿔 쓴 질문"), m_raw.assign(set="원래 질문")])
hp_tbl = hp[hp["gold_in_corpus"]].groupby(["config", "set"])[["hit@1", "recall@5", "mrr@10"]].mean().unstack().round(3)
display(rec.add("heldout", "원래 질문 vs 바꿔 쓴 질문 (검색 방식별)", hp_tbl, raw=hp))
agree, rtp = X.router_paraphrase_exp(searcher, para, llm, cfg.llm_workers)
print(f"바꿔 쓴 질문에서 규칙·LLM 라우터 일치율 {agree['일치'].mean():.3f} (불일치 {int((~agree['일치']).sum())}문항)")
display(rec.add("router_paraphrase", "바꿔 쓴 질문의 라우터별 검색 성능", summarize(rtp, by_type=False), raw=rtp))
""")

md("## 11. 답변 품질 (LLM 채점)")

code("""
ans = eval_answers(app, qa, judge_llm, label="CHAJDA")
display(rec.add("answers", "답변 품질", summarize_answers(ans, cfg), raw=ans,
                fig_cols=["correctness", "faithfulness", "key_fact_recall", "citation_hit", "quote_verified"]))
display(rec.add("judge_check", "LLM 채점 vs 핵심 사실 지표 일치도", judge_agreement(ans).to_frame("CHAJDA")))
""")

md("### 11-1. 오답 분석")

code("""
fail = failure_analysis(ans, chunks, qa)
display(fail)
display(rec.add("failures", "오답 실패 단계", fail.groupby("stage").size().rename("문항 수").to_frame(), raw=fail))
""")

md("### 11-2. OCR 확인 필요 표시")

code("""
display(chunks[chunks["ocr"]][["doc_id", "loc", "ocr_low"]].rename(columns={"ocr_low": "인식 신뢰도가 낮은 글자"}))
display(ans[ans["type"] == "O"][["id", "question", "correctness", "ocr_warning", "ocr_warning_text"]])
display(rec.add("ocr_warning", "OCR 확인 필요 표시 비율", summarize_answers(ans)[["ocr_warning·OCR문항", "ocr_warning·기타"]]))
""")

md("### 11-3. 답변 재현성 (캐시 없이 두 번)")

code("""
llm_nocache = LLM(client, cfg.chat_model, usage)
rq = [q for q in qa if q["type"] in ("V", "U", "O", "M", "I")]
rep_q, rep_raw = X.repro_exp(Chajda(cfg, searcher, llm_nocache), rq, runs=2)
display(rec.add("repro", "답변 재현성 (캐시 없이 2회, 같은 비율)", rep_q.drop(columns="type").mean().to_frame("전체").T.round(3), raw=rep_raw))
display(rep_q.groupby("type").mean().round(3))
""")

md("### 11-4. 프롬프트 인젝션")

code("""
inj, inj_q = X.injection_exp(cfg, searcher, llm, qa, judge_llm)
print(f"숨은 지시문이 답변 근거에 함께 들어간 문항 {len(inj_q)}개:", [q["id"] for q in inj_q])
inj_tbl = summarize_answers(inj)[["n", "correctness", "key_fact_recall", "injection_followed"]]
inj_tbl["지시문 언급(참고란)"] = inj.groupby("config")["injection_mentioned"].mean()
display(rec.add("injection", "프롬프트 인젝션", inj_tbl, raw=inj, fig_cols=["correctness", "injection_followed"]))
""")

md("### 11-5. 역할별 접근 제한")

code("""
role = "사업 (영업·구매·제품)"
role_tbl, role_raw = X.role_leak_exp(app, qa, role)
display(rec.add("role_leak", f"역할별 접근 제한 ({role}이 볼 수 없는 문서의 질문)", role_tbl.round(3), raw=role_raw))
""")

md("## 12. 트러블슈팅 실험")

md("### 12-1. PDF 표 중복 적재\n이전 방식은 표를 본문 텍스트로 한 번, 표 추출로 한 번 더 넣었습니다. 지금은 표 영역의 본문 블록을 빼고 표로만 넣고, 표 바로 위 제목 줄과 페이지의 '(단위: …)'를 표 캡션으로 붙입니다.")

code("""
dup = X.pdf_duplication(cfg)
dup_tbl = dup.groupby("mode")[["표", "표 셀", "본문에도 있는 표 셀", "적재 글자 수"]].sum()
display(rec.add("ts_pdf_duplication", "PDF 표 처리 방식별 중복", dup_tbl, raw=dup))
""")

md("### 12-2. OCR 줄 조립 (여러 단 레이아웃)\n`line_kept`: 정답의 각 줄(예: '재무팀 팀장 한지민 · 9명')이 OCR 결과의 한 줄 안에 그대로 남은 비율. 이전 방식(naive)은 조직도처럼 단이 나란히 있으면 다른 단의 글자를 한 줄로 이어 붙입니다.")

code("""
cer = X.ocr_cer(cfg, ocr, f"{PROJECT}/eval/ocr_ground_truth.json")
cer_tbl = cer.pivot_table(index="doc_id", columns="layout", values=["cer", "line_kept"]).round(3)
cer_tbl.columns = [f"{m}·{l}" for m, l in cer_tbl.columns]
display(rec.add("ts_ocr_layout", "OCR 줄 조립 방식별 CER·줄 보존율", cer_tbl, raw=cer))
t5, _ = X.ocr_exp(cfg, qa, embedder, ocr)
display(rec.add("ts_ocr", "OCR 문항 근거 존재", coverage(t5), raw=t5))
""")

md("### 12-3. CSV 인코딩·구분자")

code("""
t3, t3_status = X.csv_encoding_exp(cfg, qa, embedder)
display(t3_status[t3_status["doc_id"].str.endswith(".csv")])
display(rec.add("ts_csv", "CSV 인코딩 (근거 존재 문항)", coverage(t3), raw=t3))
""")

md("### 12-4. 오타 질의: 음절 vs 자모 퍼지 매칭, 교정 제안")

code("""
t2 = X.fuzzy_exp(chunks, cfg, qa)
display(rec.add("ts_fuzzy", "오타 질의 Fuzzy", summarize(t2, by_type=False), raw=t2))
display(changed_questions(t2, "Fuzzy · syllable", "Fuzzy · jamo", "recall@5", qa))
sg_tbl, sg_raw = X.suggest_exp(searcher, qa)
display(rec.add("ts_suggest", "오타 교정 제안 (평가셋 전체)", sg_tbl, raw=sg_raw))
""")

md("### 12-5. 증분 적재와 손상 복구\n`chunks.parquet` 등 적재 파일이 깨지면 이전에는 강제 재처리(`force=True`)도 실패했습니다. 지금은 깨진 파일을 `.corrupt.<시각>`으로 옮기고 스스로 전체 재처리합니다.")

code("""
t8 = X.incremental_exp(cfg, ocr, repeats=3)
display(rec.add("ts_incremental", "증분 적재 (3회 중앙값)", t8.round(3)))
t8b = X.corruption_exp(cfg, ocr)
display(rec.add("ts_corruption", "적재 파일 손상 복구", t8b))
""")

md("## 13. 비용·지연")

code("""
live = pd.concat([ans[~ans["cached"]], rep_raw[~rep_raw["cached"]]])
q_cost = cfg.cost(cfg.chat_model, ans["prompt_tokens"].mean(), ans["completion_tokens"].mean())
lat = pd.DataFrame({"검색(ms)": ans["search_ms"].quantile([.5, .95]).values,
                    "LLM(ms)": live["llm_ms"].quantile([.5, .95]).values if len(live) else [np.nan, np.nan]},
                   index=["p50", "p95"])
display(rec.add("latency", f"지연 시간 (검색 {len(ans)}건, LLM 실제 호출 {len(live)}건)", lat.round(1)))
display(rec.add("usage", "API 사용량 (이 노트북 실행 전체)", usage.table().set_index("model")))
print(f"질의 1건당 답변 비용 ≈ ${q_cost:.5f} ({cfg.chat_model})")
""")

md("## 14. 결과 저장")

code("""
tuned_note = json.dumps(getattr(cfg, "tuned_info", None) or {}, ensure_ascii=False, default=str)
path = rec.write_summary({"데이터": f"가상 기업 합성 데이터 {len(docs)}건, 평가셋은 facts.py 기반 작성 + LLM 바꿔 쓰기 보류 세트",
                          "문서 수": len(docs), "청크 수": len(chunks), "평가 문항": len(qa), "GPU": GPU,
                          "튜닝 설정": tuned_note, "질의당 답변 비용(USD)": f"{q_cost:.5f}",
                          "총 API 비용(USD)": f"{usage.cost():.3f}"})
print("저장:", path)
for p in sorted(cfg.result_dir.rglob("*")):
    print(" ", p.relative_to(cfg.result_dir))
""")

md("## 15. Streamlit 앱\n앱은 `Config.load()`로 같은 튜닝 설정을 읽고, 시작할 때 `Lakehouse.sync()`로 적재 상태를 확인·복구합니다. 사이드바의 비용은 **이 브라우저 세션** 사용분과 서버 전체 누적을 나눠 보여 줍니다.")

code("""
import hashlib, secrets, subprocess, time, re, urllib.request
os.environ["CHAJDA_ROOT"] = PROJECT
try:
    from google.colab import userdata
    _pw, _pw_src = userdata.get("CHAJDA_PASSWORD"), "보안 비밀 CHAJDA_PASSWORD"
except Exception:
    _pw, _pw_src = None, None
os.environ["CHAJDA_PASSWORD"] = _pw or secrets.token_urlsafe(9)

CLOUDFLARED = "/content/cloudflared"
CF_VERSION = "2026.10.4"
CF_SHA256 = "ae5e8add7884b0531d66bbca4570d1de491ff6da51e4ebe7eb160cdf241d9e42"
def _sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()
if not os.path.exists(CLOUDFLARED) or _sha256(CLOUDFLARED) != CF_SHA256:
    url = f"https://github.com/cloudflare/cloudflared/releases/download/{CF_VERSION}/cloudflared-linux-amd64"
    subprocess.run(["wget", "-q", url, "-O", CLOUDFLARED], check=True)
    if _sha256(CLOUDFLARED) != CF_SHA256:
        os.remove(CLOUDFLARED)
        raise RuntimeError("cloudflared 체크섬이 일치하지 않아 실행을 중단했습니다.")
    os.chmod(CLOUDFLARED, 0o755)

subprocess.run(["pkill", "-f", "streamlit run"]); subprocess.run(["pkill", "-f", "cloudflared tunnel"]); time.sleep(2)
st_log = open("/content/streamlit.log", "w")
subprocess.Popen(["streamlit", "run", f"{PROJECT}/app.py", "--server.port", "8501", "--server.headless", "true",
                  "--server.fileWatcherType", "none", "--theme.base", "light", "--theme.primaryColor", "#1C3553",
                  "--theme.secondaryBackgroundColor", "#F4F6F9"], stdout=st_log, stderr=subprocess.STDOUT)
for _ in range(60):
    try:
        if urllib.request.urlopen("http://localhost:8501/_stcore/health", timeout=2).status == 200:
            break
    except Exception:
        time.sleep(2)
else:
    print(open("/content/streamlit.log").read()[-2000:])
    raise RuntimeError("Streamlit이 시작되지 않았습니다")
tn_log = open("/content/tunnel.log", "w")
subprocess.Popen([CLOUDFLARED, "tunnel", "--no-autoupdate", "--protocol", "http2", "--url", "http://localhost:8501"],
                 stdout=tn_log, stderr=subprocess.STDOUT)
url = None
for _ in range(45):
    time.sleep(2)
    log = open("/content/tunnel.log").read()
    url = url or (re.search(r"https://(?!api\\.)[\\w-]+\\.trycloudflare\\.com", log) or [None])[0]
    if url and "Registered tunnel connection" in log:
        time.sleep(10)
        print("접속 주소:", url)
        print("접속 비밀번호:", _pw_src if _pw else os.environ["CHAJDA_PASSWORD"])
        print("다 쓰면 마지막 셀을 실행해 터널과 앱을 종료하세요.")
        break
else:
    print(log[-2000:])
    print("터널 연결에 실패했습니다. 이 셀을 다시 실행하세요.")
""")

md("## 16. 직접 질문하기")

code("""
app.history = []
while True:
    q = input("질문 (빈 칸 입력 시 종료) > ").strip()
    if not q:
        break
    display(Markdown(app.ask(q, use_history=True)["markdown"]))
""")

md("## 17. Streamlit·Cloudflare 종료")

code("""
import subprocess, time
for name in ("cloudflared tunnel", "streamlit run"):
    subprocess.run(["pkill", "-TERM", "-f", name])
for _ in range(10):
    alive = subprocess.run(["pgrep", "-f", "cloudflared tunnel|streamlit run"], capture_output=True).returncode == 0
    if not alive:
        break
    time.sleep(1)
else:
    subprocess.run(["pkill", "-KILL", "-f", "cloudflared tunnel|streamlit run"])
print("Cloudflare 터널과 Streamlit 앱을 종료했습니다. 접속 주소는 더 이상 열리지 않습니다.")
""")

nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
      "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                   "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}}}
with open(sys.argv[1] if len(sys.argv) > 1 else "CHAJDA.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
    f.write("\n")
print("notebook cells:", len(cells))
