"""기존 방식과 개선 방식 비교 (README 10장 트러블슈팅의 '기존 방식' 숫자)

README 10-2·10-3·10-4·10-5의 결과 중 노트북에 없는 숫자를 다시 계산한다.
기존 방식은 원래 코드가 남아 있지 않아, README 각 항목의 **원인**에 적은 이전 규칙을 다시 구현해
같은 데이터에 적용한다.

실행 (프로젝트 폴더에서):
    python dev/compare_baselines.py

- OpenAI API를 호출하지 않는다. 임베딩은 artifacts/emb_cache.sqlite에 저장된 값만 쓴다.
- 어떤 파일도 쓰거나 바꾸지 않고, 결과를 화면에만 출력한다.
- 읽는 파일: artifacts/chunks.parquet, artifacts/vectors_main.npy, artifacts/emb_cache.sqlite,
  artifacts/llm_cache.sqlite, results/answers_raw.csv, eval/qa_set.jsonl, eval/qa_paraphrase.jsonl,
  tests/test_core.py
- 노트북을 다시 실행해 답변·적재 결과가 바뀌면 숫자도 그에 맞게 달라질 수 있다.
"""
import json
import re
import sqlite3
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chajda import router as R  # noqa: E402
from chajda.config import Config  # noqa: E402
from chajda.evaluation import load_qa, relevant_mask  # noqa: E402
from chajda.generator import quote_ok  # noqa: E402
from chajda.pipeline import Chajda, Searcher, doc_status, safe_regex  # noqa: E402

CFG = Config.load(ROOT)
CHUNKS = pd.read_parquet(ROOT / "artifacts" / "chunks.parquet")
QA = load_qa(ROOT / "eval" / "qa_set.jsonl")
PARA = [json.loads(l) for l in open(ROOT / "eval" / "qa_paraphrase.jsonl", encoding="utf-8") if l.strip()]


def title(s):
    print(f"\n{'=' * 70}\n{s}\n{'=' * 70}")


# =====================================================================
# 10-2. 정답이 후보 안에 들어온 비율 (리랭커 없는 하이브리드 검색)
# =====================================================================
def section_10_2():
    title("10-2. 정답이 후보 상위 5·10·30개 안에 들어온 비율 (리랭커 없음)")
    from chajda.embedders import EmbeddingCache, OpenAIEmbedder
    try:
        import kiwipiepy
        print(f"kiwipiepy {getattr(kiwipiepy, '__version__', '?')} "
              "(결과 파일과 Kiwi 버전이 다르면 개선 방식 숫자가 조금 달라질 수 있음)")
    except ImportError:
        pass
    emb = OpenAIEmbedder(None, CFG.embed_model, EmbeddingCache(ROOT / "artifacts" / "emb_cache.sqlite"))
    vecs = np.load(ROOT / "artifacts" / "vectors_main.npy")
    qa = [q for q in QA if q["answerable"] and not q.get("regex")]
    for label, tok in (("기존 방식 (공백 분리)", "whitespace"), ("개선 방식 (Kiwi + 코드 보존)", "kiwi")):
        s = Searcher(CHUNKS, CFG.replace(tokenizer=tok, use_reranker=False), emb, None, vectors=vecs)
        hit = {5: [], 10: [], 30: []}
        mrr = []
        try:
            for q in qa:
                rel, _ = relevant_mask(q, s.chunks)
                if not rel.any():
                    continue
                hits, _ = s.run(q["question"], "auto", k=30, use_cache=False)
                first = next((r for r, h in enumerate(hits, 1) if rel[h["idx"]]), None)
                for k in hit:
                    hit[k].append(bool(first and first <= k))
                mrr.append(1 / first if first and first <= 10 else 0.0)
        except Exception as e:  # 캐시에 없는 질의 임베딩이 있으면 API가 필요하다
            print(f"{label}: 건너뜀 (질의 임베딩이 캐시에 없음: {type(e).__name__})")
            continue
        print(f"{label}: {len(mrr)}문항 | 상위 5개 {np.mean(hit[5]):.3f} | 상위 10개 {np.mean(hit[10]):.3f} | "
              f"상위 30개 {np.mean(hit[30]):.3f} | MRR@10 {np.mean(mrr):.3f}")


# =====================================================================
# 10-3. 패턴 질의
# =====================================================================
DANGEROUS = [r"(a+)+$", r"(a|aa)+$", r"(?:\.\w+)+", r"((ab)*c)+", r"(a)\1", r"a+b+c+d+e+", r"\w*\w*\w*!", r".*.*@@",
             r"[\s\S]{1,900}[\s\S]{1,900}[\s\S]{1,900}QQ"]          # tests/test_core.py의 위험 패턴
SUBJECT = ["대한정밀 이메일 목록", "인사팀 연락처 목록 보여줘", "장애 보고서 날짜 목록", "대한정밀 전화번호가 들어간 문서 모두"]
LISTS = ["이메일 주소가 들어간 문서 전부", "사내 이메일 목록", "모든 문서에서 전화번호 찾아줘", "연락처 목록 보여줘",
         "전체 문서의 사업자번호 목록", "전화번호가 들어간 문서 모두 찾아줘", "사업자등록번호가 포함된 문서 목록",
         "장애 번호가 들어간 문서 모두", "전화번호가 들어간 문서는 몇 개야?", "전화번호가 들어간 문서가 몇 개인지 알려줘"]


def _compiles(q):
    try:
        re.compile(q)
        return True
    except re.error:
        return False


def old_nl_pattern(q):
    """기존 규칙: 형식 이름 앞의 대상을 확인하지 않는다(README 10-3 원인)."""
    if R._INTERROGATIVE.search(q):
        return None
    for name in sorted(R.PATTERNS, key=len, reverse=True):
        i = q.find(name)
        rest = q[i + len(name):]
        if i >= 0 and (R._AFTER_NAME.search(rest) or (R._ALL_DOCS.search(q) and R._EXTRACT.search(rest))):
            return R.PATTERNS[name]
    return None


def old_route(q):
    q = q.strip()
    if (R._REGEX_HINT.search(q) and _compiles(q)) or old_nl_pattern(q):
        return "regex"
    if R._ASK.search(q):
        return "question"
    return "keyword" if len(q.split()) <= 3 or R._CODE.search(q) else "question"


def section_10_3():
    title("10-3. 패턴 질의")
    import regex as rx_pkg

    # 응답 없음: 기존 방식은 검사 없이 실행, 개선 방식은 safe_regex로 실행 전에 차단
    good = list(dict.fromkeys(list(R.PATTERNS.values())
                              + [q["regex"] for q in QA if q.get("regex") and q["regex"] == q["question"]]))
    print(f"[응답 없음] 위험 패턴 {len(DANGEROUS)}개 중 차단: 기존 0 (검사 없음) → 개선 {sum(not safe_regex(p) for p in DANGEROUS)}")
    print(f"            정상 패턴 {len(good)}개 중 통과: 개선 {sum(safe_regex(p) for p in good)}")

    def scan(pat, texts, cap=10.0):
        t0 = time.perf_counter()
        try:
            for t in texts:
                left = cap - (time.perf_counter() - t0)
                if left <= 0:
                    raise TimeoutError
                list(pat.finditer(t, timeout=left))
            return f"{time.perf_counter() - t0:.3f}초"
        except TimeoutError:
            return f"{cap:.0f}초 넘김(중단)"
    bodies = CHUNKS["body"].tolist()
    print("            검사 없이 실행했을 때 걸리는 시간 (최대 10초에서 중단):")
    for p in DANGEROUS:
        pat = rx_pkg.compile(p)
        print(f"              {p:45s} 문서 {len(bodies)}청크: {scan(pat, bodies):>12s} | "
              f"'a'*40+'!': {scan(pat, ['a' * 40 + '!'])}")

    # 안내 없는 검색 전환: 제한 시간을 0초로 줄여 초과 상황을 만든다
    s = Searcher(CHUNKS, CFG, embedder=None, reranker=None)
    app = Chajda(CFG, s, None)
    reg = [q for q in QA if q.get("regex")]
    s.r["regex"].timeout = 1e-9
    empty = notice = keep = 0
    for q in reg:
        r = app.retrieve(q["question"])
        out = app.answer(q["question"], r)
        empty += not r.get("regex_matches")          # 결과가 비면 기존 규칙은 안내 없이 키워드 검색으로 전환
        keep += r["route"] == "regex"
        notice += "일부만" in out["caveats"]
    s.r["regex"].timeout = 2.0
    real_timeouts = sum(bool(app.retrieve(q["question"]).get("regex_partial")) for q in reg)
    print(f"[안내 없는 검색 전환] 시간 제한을 넘기도록 만든 정규식 {len(reg)}문항")
    print(f"            기존: 결과가 비어 안내 없이 키워드 검색으로 전환 {empty}문항")
    print(f"            개선: 정규식 경로 유지 {keep}문항, '일부만 포함' 안내 {notice}문항")
    print(f"            실제 제한(2초)에서 시간을 넘긴 문항: {real_timeouts}")

    # 대상 무시: 라우터 비교
    print(f"[대상 무시] 대상을 지정한 목록 요청 {len(SUBJECT)}개 중 regex로 보냄: "
          f"기존 {sum(old_route(q) == 'regex' for q in SUBJECT)} → 개선 {sum(R.rule_route(q) == 'regex' for q in SUBJECT)}")
    print(f"            개선 방식의 경로: {[R.rule_route(q) for q in SUBJECT]}")
    print(f"            대상 없는 문서 목록 요청 {len(LISTS)}개 중 regex로 보냄: "
          f"기존 {sum(old_route(q) == 'regex' for q in LISTS)} / 개선 {sum(R.rule_route(q) == 'regex' for q in LISTS)}")
    real = [(q["question"], q["route"]) for q in QA + PARA]
    print(f"            실제 질문 {len(real)}개에서 두 방식의 분류가 다른 질문: "
          f"{sum(old_route(t) != R.rule_route(t) for t, _ in real)}개")


# =====================================================================
# 10-4. 버전 질문 오인식
# =====================================================================
OLD_VERSION = re.compile(r"v\d+\.\d+|전|바뀌")   # README 10-4 원인: 버전 표기나 '전', '바뀌'가 있으면 버전 질문
VERSION_CASES = [   # tests/test_core.py의 test_history_scope 사례 (질문, 기대 범위)
    ("펌웨어 v2.4.0 장애 이후 원격근무 규정은?", "none"), ("비밀번호는 언제 바뀌어?", "none"),
    ("인사규정 v3.2 전 직원 적용돼?", "explicit"), ("더 오래된 노트북 자산 목록", "none"),
    ("SEON API v1.3 인증 방식은?", "none"), ("원격근무는 일주일에 몇 번까지 할 수 있어?", "none"),
    ("인사규정 이전 버전에서는 원격근무를 일주일에 몇 번까지 할 수 있었어?", "previous"),
    ("이전 인사규정 기준으로 원격근무 횟수는?", "previous"),
    ("원격근무 횟수 규정은 버전별로 어떻게 바뀌어 왔어?", "all"),
    ("인사규정 v3.0에서는 원격근무 승인을 누구에게 언제까지 받아야 했어?", "explicit"),
    ("그보다 더 이전 버전은?", "older"), ("인사규정 v3.1의 이전 버전에서는 원격근무 승인을 누구에게 받았어?", "older"),
    ("그럼 더 이전에는?", "older"), ("더 예전에는 어땠어?", "older"), ("전전 판에서는?", "older"),
    ("인사규정 v3.2 전에는 원격근무 몇 번이었어?", "older"), ("확정안에서 인프라운영팀 예산은 얼마야?", "none"),
    ("주소가 바뀐 거래처", "none"), ("원격근무 관련 규정이 예전과 달라진 점이 뭔지 알려줄 수 있을까?", "previous"),
    ("전전년도 매출은?", "none"), ("그 전 판매 실적은?", "none"),
]
TRUE_VERSION_IDS = {"V04", "V06", "V07", "V08", "V09"}   # 지난 버전·비교·이력을 묻는 평가셋 문항(바꿔 쓴 질문 포함)


def section_10_4():
    title("10-4. 버전 질문 오인식")
    st = doc_status(CHUNKS)
    ver = dict(zip(CHUNKS["doc_id"], CHUNKS["version"]))
    known = {ver[d] for d, s in st.items() if s != "single" and ver.get(d)}
    old = lambda q: bool(OLD_VERSION.search(q))
    new = lambda q: R.history_scope(q, known) != "none"

    neg = [q for q, s in VERSION_CASES if s == "none"]
    pos = [q for q, s in VERSION_CASES if s != "none"]
    print(f"[테스트 사례 {len(VERSION_CASES)}개]")
    print(f"  버전 질문이 아닌데 버전 질문으로 분류 ({len(neg)}개 중): 기존 {sum(map(old, neg))} / 개선 {sum(map(new, neg))}")
    print(f"  버전 질문을 놓침 ({len(pos)}개 중): 기존 {sum(not old(q) for q in pos)} / 개선 {sum(not new(q) for q in pos)}")
    print(f"  기존 방식이 잘못 분류한 사례: {[q for q in neg if old(q)]}")

    rows = [(q["id"], q["question"], q["id"].rstrip("p") in TRUE_VERSION_IDS) for q in QA + PARA if not q.get("regex")]
    n_orig = sum(not i.endswith("p") for i, _, _ in rows)
    negs = [(i, t) for i, t, y in rows if not y]
    poss = [(i, t) for i, t, y in rows if y]
    print(f"[실제 질문 {len(rows)}개] (평가셋 {n_orig}문항(정규식 제외) + 바꿔 쓴 질문 {len(rows) - n_orig}문항)")
    print(f"  버전 질문이 아닌데 버전 질문으로 분류 ({len(negs)}개 중): "
          f"기존 {sum(old(t) for _, t in negs)} / 개선 {sum(new(t) for _, t in negs)}")
    print(f"  버전 질문을 놓침 ({len(poss)}개 중): 기존 {sum(not old(t) for _, t in poss)} / 개선 {sum(not new(t) for _, t in poss)}")
    print(f"  기존 방식이 잘못 분류: {[i for i, t in negs if old(t)]}")
    print(f"  기존 방식이 놓침: {[i for i, t in poss if not old(t)]}")


# =====================================================================
# 10-5. 인용 검증
# =====================================================================
def _src_no(s):
    m = re.search(r"\d+", str(s))
    return int(m.group()) if m else 0


def old_exact(q, body):
    """기존 방식 ①: 글자 그대로 비교. '…'로 나눈 조각은 위치와 관계없이 각각 원문에 있으면 인정."""
    frags = [f.strip() for f in re.split(r"…|\.{3,}", q or "") if f.strip()]
    return bool(frags) and all(f in body for f in frags)


def _strip_all(s):
    return re.sub(r"[^0-9a-z가-힣]", "", unicodedata.normalize("NFKC", s or "").lower())


def old_strip(q, body):
    """기존 방식 ②: 공백·문장부호를 모두 지우고 비교. 조각 위치 무관, 최소 길이 없음."""
    frags = [f for f in (_strip_all(x) for x in re.split(r"…|\.{3,}", q or "")) if f]
    nb = _strip_all(body)
    return bool(frags) and all(f in nb for f in frags)


def section_10_5():
    title("10-5. 인용 검증")
    ans = pd.read_csv(ROOT / "results" / "answers_raw.csv")
    ch = CHUNKS.set_index("chunk_id")
    db = sqlite3.connect(f"file:{ROOT / 'artifacts' / 'llm_cache.sqlite'}?mode=ro", uri=True)
    cached = []
    for (v,) in db.execute("SELECT v FROM llm"):
        try:
            c = json.loads(json.loads(v)["content"])
        except (ValueError, KeyError, TypeError):
            continue
        if isinstance(c, dict) and "citations" in c:
            cached.append(c)
    db.close()

    rows, unmatched = [], []
    for r in ans.itertuples():
        if not r.answerable:
            continue
        ctx = [ch.loc[c, "body"] for c in json.loads(r.context_chunks)]
        body = lambda k: ctx[k - 1] if 1 <= k <= len(ctx) else ""
        pick = None
        for c in (c for c in cached if c.get("answer") == r.answer_only and len(c.get("citations") or []) == int(r.n_citations)):
            ok = [quote_ok(x["quote"], body(_src_no(x["source"]))) for x in c["citations"]]
            if abs((sum(ok) / len(ok) if ok else 0.0) - float(r.quote_verified)) < 1e-9:   # 결과 파일과 같은 답변인지 확인
                pick = c
                break
        if pick is None:
            unmatched.append(r.id)
            continue
        for x in pick["citations"]:
            b = body(_src_no(x["source"]))
            rows.append({"new": quote_ok(x["quote"], b), "old1": old_exact(x["quote"], b), "old2": old_strip(x["quote"], b)})
    df = pd.DataFrame(rows)
    print(f"[실제 답변] 답이 있는 답변 {ans['answerable'].sum() - len(unmatched)}개의 인용 {len(df)}개"
          + (f" (캐시에서 찾지 못한 답변: {unmatched})" if unmatched else ""))
    for name, col in (("기존 방식 ① (글자 그대로 비교)", "old1"), ("기존 방식 ② (기호 모두 제거)", "old2"), ("개선 방식", "new")):
        print(f"  {name:28s} 일치 {int(df[col].sum()):3d} / 불일치 {int((~df[col]).sum()):3d}")
    print(f"  ①이 거부하고 개선이 인정: {int((~df.old1 & df.new).sum())}개 | ①이 인정하고 개선이 거부: {int((df.old1 & ~df.new).sum())}개")
    print(f"  ②와 개선의 판정이 다른 인용: {int((df.old2 != df.new).sum())}개")

    # 회귀 테스트 사례: tests/test_core.py의 인용 검증 테스트를 실행하며 quote_ok 호출을 기록한다
    try:
        sys.path.insert(0, str(ROOT / "tests"))
        import test_core
    except ImportError as e:
        print(f"[테스트 사례] 건너뜀 (tests/test_core.py를 불러오지 못함: {e}; pytest 필요)")
        return
    rec, orig = [], test_core.quote_ok

    def spy(q, b, *a, **k):
        v = orig(q, b, *a, **k)
        rec.append((q, b, v))
        return v
    test_core.quote_ok = spy
    try:
        for n in sorted(n for n in dir(test_core) if n.startswith("test_quote")):
            getattr(test_core, n)()        # 테스트가 통과하므로 기록된 현재 판정 = 기대 판정
    finally:
        test_core.quote_ok = orig
    print(f"[테스트 사례] 인용 검증 테스트의 판정 {len(rec)}개")
    for name, fn in (("기존 방식 ①", old_exact), ("기존 방식 ②", old_strip)):
        wrong = [(q, exp) for q, b, exp in rec if fn(q, b) != exp]
        fr = sum(exp for _, exp in wrong)
        print(f"  {name}: 바르게 판정 {len(rec) - len(wrong)} / {len(rec)} "
              f"(정상 인용 거부 {fr}개, 틀린 인용 통과 {len(wrong) - fr}개)")
    print(f"  개선 방식: 바르게 판정 {len(rec)} / {len(rec)}")


if __name__ == "__main__":
    for fn in (section_10_2, section_10_3, section_10_4, section_10_5):
        try:
            fn()
        except Exception as e:
            print(f"[{fn.__name__}] 실패: {type(e).__name__}: {e}")
