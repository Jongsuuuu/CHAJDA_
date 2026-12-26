"""찾다(CHAJDA) Streamlit 앱"""
import hashlib
import hmac
import html
import os
import re
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(os.environ.get("CHAJDA_ROOT", Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT))

from openai import OpenAI  # noqa: E402

from chajda.config import Config  # noqa: E402
from chajda.evidence import DocIndex, _cells  # noqa: E402
from chajda.generator import _md, _src_no  # noqa: E402
from chajda.ingest import Lakehouse, resolve  # noqa: E402
from chajda.llm import Usage  # noqa: E402
from chajda.ocr import OCR, has_gpu  # noqa: E402
from chajda.retrievers import compile_user  # noqa: E402
from chajda.system import build_app  # noqa: E402
from chajda.text import kiwi_tokens  # noqa: E402

st.set_page_config(page_title="찾다", layout="wide", initial_sidebar_state="expanded")

ROUTE_LABEL = {"keyword": "키워드 검색", "question": "질문 검색", "regex": "패턴 검색"}
STATUS = {"current": ("최신본", "current"), "previous": ("직전 버전", "old"), "superseded": ("구버전", "old"),
          "draft": ("초안", "draft"), "single": ("", "single")}
QUICK = {"전화번호": "전화번호가 들어간 문서 모두", "이메일": "이메일이 들어간 문서 모두",
         "사업자번호": "사업자등록번호가 들어간 문서 모두", "장애 번호": "장애 번호가 들어간 문서 모두"}
EXAMPLES = [("원격근무는 일주일에 몇 번까지 할 수 있어?", "규정 질문"),
            ("인프라운영팀 2026년 예산은 초안과 확정안이 어떻게 달라?", "버전 비교"),
            ("INC-2025-0587", "문서 번호"),
            ("전화번호가 들어간 문서 모두 찾아줘", "패턴 찾기")]

CSS = """
<style>
@import url("https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/variable/pretendardvariable-dynamic-subset.min.css");
:root { --ink:#1C3553; --text:#1E2430; --muted:#5F6B7A; --line:#DCE2EA; --surface:#F4F6F9; --marker:#FFE27A;
        --ok:#2E7D5B; --old:#8A94A3; --draft:#B7791F; }
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp h1, .stApp h2, .stApp h3, .stApp button p, .stApp div.wm, .stApp div.doc, .stApp .brand, .stApp .scope, .stApp .hint, .stApp .side-foot, .stApp .meta span, .stApp .rewrite, .stApp .docs-title, .stApp .empty, .stApp .ev, .stApp .src, .stApp table.srct { font-family: "Pretendard Variable", Pretendard, -apple-system, "Apple SD Gothic Neo", "Malgun Gothic", sans-serif; }
.block-container, [data-testid="stMainBlockContainer"] { max-width: 880px; padding-top: 5rem !important; }
.brand { display:flex; align-items:baseline; gap:.9rem; margin-bottom:.2rem; }
.brand .wm { font-size:2.6rem; line-height:1.35; padding-top:.1em; font-weight:800; letter-spacing:-.04em; color:var(--ink); margin:0;
            background:linear-gradient(transparent 62%, var(--marker) 62%, var(--marker) 90%, transparent 90%); }
.brand .tag { color:var(--muted); font-size:1rem; }
div.scope { color:var(--muted); font-size:.86rem; margin:.1rem 0 1.4rem; }
div.scope b { color:var(--text); font-weight:600; }
.empty h3 { font-size:1.35rem; font-weight:700; color:var(--text); margin:1.6rem 0 .3rem; }
.empty p { color:var(--muted); margin:0 0 1rem; line-height:1.6; }
.meta { display:flex; flex-wrap:wrap; gap:.4rem; margin:.6rem 0 .2rem; }
.meta span { font-size:.78rem; color:var(--muted); background:var(--surface); border:1px solid var(--line); border-radius:999px; padding:.12rem .6rem; }
.meta span.warn { color:#8A4B00; background:#FFF4DE; border-color:#F2D7A6; }
div.rewrite { font-size:.84rem; color:var(--muted); margin:.2rem 0 0; }
.docs-title { font-size:.95rem; font-weight:700; color:var(--text); margin:1.2rem 0 .5rem; }
.ev { border:1px solid var(--line); border-left:4px solid var(--line); border-radius:6px; padding:.75rem .95rem .65rem; margin:.25rem 0 .2rem; background:#fff; }
.ev.current { border-left-color:var(--ok); } .ev.old { border-left-color:var(--old); } .ev.draft { border-left-color:var(--draft); }
.ev .head { display:flex; align-items:center; gap:.45rem; flex-wrap:wrap; }
.ev .stag { font-size:.72rem; font-weight:700; color:#fff; background:var(--ink); border-radius:4px; padding:.05rem .4rem; }
.ev .name { font-weight:650; color:var(--text); font-size:.93rem; }
.ev .ver { color:var(--muted); font-size:.76rem; margin-left:auto; }
.badge { font-size:.72rem; font-weight:600; border-radius:4px; padding:.05rem .4rem; }
.badge.current { color:var(--ok); background:#E6F3EC; } .badge.old { color:#566170; background:#EDEFF2; } .badge.draft { color:var(--draft); background:#FBF1E1; }
.ev dl { display:grid; grid-template-columns:2.8rem 1fr; gap:.3rem .7rem; margin:.6rem 0 0; }
.ev dt { color:var(--muted); font-size:.78rem; font-weight:600; padding-top:.12rem; }
.ev dd { margin:0; font-size:.87rem; line-height:1.6; color:#39424F; overflow-wrap:anywhere; }
.ev code { font-size:.82rem; }
.okv { color:var(--ok); font-size:.76rem; font-weight:600; margin-left:.4rem; white-space:nowrap; }
.ngv { color:#8A4B00; font-size:.76rem; font-weight:600; margin-left:.4rem; white-space:nowrap; }
.dim { color:var(--muted); }
.ev mark, .src mark, table.srct mark, .stMarkdown mark { background:linear-gradient(transparent 45%, var(--marker) 45%); color:inherit; padding:0 .05em; }
.src { border:1px solid var(--line); border-radius:6px; font-size:.87rem; line-height:1.65; max-height:60vh; overflow:auto; }
.src .ln { display:grid; grid-template-columns:3.2rem 1fr; padding:.12rem .7rem .12rem 0; }
.src .ln.hit { background:#FFF6D1; box-shadow:inset 3px 0 0 #E8B500; }
.src .no { color:var(--muted); text-align:right; padding-right:.9rem; font-variant-numeric:tabular-nums; user-select:none; }
.src .gap { color:var(--muted); font-size:.78rem; padding:.3rem .9rem; background:var(--surface); }
table.srct { border-collapse:collapse; width:100%; font-size:.84rem; }
table.srct th, table.srct td { border-bottom:1px solid var(--line); padding:.35rem .55rem; text-align:left; }
table.srct th { background:var(--surface); color:var(--text); font-weight:600; position:sticky; top:0; }
table.srct td.no { color:var(--muted); font-variant-numeric:tabular-nums; width:2.6rem; }
table.srct tr.hit td { background:#FFF6D1; }
.srcwrap { max-height:60vh; overflow:auto; border:1px solid var(--line); border-radius:6px; }
.srchead { color:var(--muted); font-size:.85rem; margin:-.3rem 0 .7rem; }
section[data-testid="stSidebar"] { background:var(--surface); border-right:1px solid var(--line); }
section[data-testid="stSidebar"] h2 { font-size:1rem; font-weight:700; color:var(--text); margin:.6rem 0 .2rem; }
div.side-foot { color:var(--muted); font-size:.78rem; line-height:1.6; }
.stButton > button { border-radius:8px; border-color:var(--line); text-align:left; justify-content:flex-start; }
.stButton > button:hover { border-color:var(--ink); color:var(--ink); }
.stButton > button:focus-visible { outline:2px solid var(--ink); outline-offset:2px; }
[data-testid="stBaseButton-tertiary"] { color:var(--ink) !important; font-weight:600; margin:-.15rem 0 .5rem .2rem; padding:0 !important; min-height:0 !important; }
[data-testid="stBaseButton-tertiary"] p { font-size:.84rem !important; text-decoration:underline; text-underline-offset:3px; }
div.hint { color:var(--muted); font-size:.8rem; line-height:1.5; margin:-.5rem 0 .8rem 2.6rem; }
@media (prefers-reduced-motion: reduce) { * { transition:none !important; animation:none !important; } }
</style>
"""


def friendly_error(e):
    msg, kind = str(e), type(e).__name__
    if "insufficient_quota" in msg:
        return "OpenAI 사용 한도를 모두 썼습니다. platform.openai.com 결제 설정에서 한도를 확인하세요."
    if "Authentication" in kind or "401" in msg:
        return "API 키를 인식하지 못했습니다. 노트북 2번 셀에서 키를 다시 입력한 뒤 Streamlit 셀을 다시 실행하세요."
    if "RateLimit" in kind or "429" in msg:
        return "요청이 몰려 잠시 제한되었습니다. 10초쯤 뒤에 같은 질문을 다시 보내세요."
    if "Timeout" in kind or "Connection" in kind:
        return "OpenAI 서버에 연결하지 못했습니다. 잠시 뒤 다시 보내세요."
    return f"답변을 만들지 못했습니다({kind}). 같은 질문을 한 번 더 보내 보고, 계속되면 노트북의 streamlit.log를 확인하세요."


@st.cache_resource(show_spinner="문서와 검색 인덱스를 불러오는 중입니다. 처음 한 번만 1~2분 걸립니다.")
def load_app():
    """서버 전체가 함께 쓰는 구성 요소(문서·인덱스·모델). 설정은 노트북의 자동 최적화 결과(tuned_config.json)를 따른다."""
    cfg = Config.load(ROOT)
    if not os.environ.get("OPENAI_API_KEY"):
        st.error("OPENAI_API_KEY가 없습니다. 노트북 2번 셀을 실행한 뒤 Streamlit 셀을 다시 실행하세요.")
        st.stop()
    if not any(cfg.data_dir.rglob("*")):
        st.error("data 폴더가 비어 있습니다. 노트북의 데이터 적재 셀을 먼저 실행하세요.")
        st.stop()
    gpu = has_gpu()
    # OCR 모델은 캐시에 없는 이미지가 있을 때만 실제로 불러온다(원시 OCR 결과가 캐시에 있으면 즉시 끝남)
    ocr = OCR(cfg.ocr_langs, gpu=gpu, cache_path=cfg.artifact_dir / "ocr_cache.sqlite", low_conf=cfg.ocr_low_conf)
    # sync: 바뀐 파일이 없으면 0.1초 안에 끝나고, 적재 파일이 깨졌거나 설정과 맞지 않으면 스스로 복구·재처리한다
    rep, chunks, docs = Lakehouse(cfg, ocr).sync()
    if not len(chunks):
        st.error("적재된 문서가 없습니다. 노트북의 데이터 적재 셀을 먼저 실행하세요.")
        st.stop()
    if "dept" not in docs:
        docs["dept"] = docs["folder"].map(lambda f: str(f).split("/")[0])
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"], timeout=60, max_retries=2)
    server_usage = Usage(cfg)  # 모든 세션 합계(공유 객체에 연결). 세션별 비용은 track()으로 따로 센다
    app, info = build_app(cfg, chunks, client, server_usage, gpu=gpu)
    info["sync"] = rep.summary()
    info["tuned"] = getattr(cfg, "tuned_info", None)
    return app, docs, server_usage, DocIndex(app.searcher.chunks), info


def ask(q):
    st.session_state.pending = q


def check_password():
    secret = os.environ.get("CHAJDA_PASSWORD", "")
    if not secret or st.session_state.get("auth_ok"):
        return
    st.markdown('<div class="brand"><div class="wm">찾다</div></div>', unsafe_allow_html=True)
    pw = st.text_input("접속 비밀번호", type="password", help="노트북의 Streamlit 셀이 출력한 비밀번호를 입력하세요.")
    if pw:
        if hmac.compare_digest(hashlib.sha256(pw.encode()).digest(), hashlib.sha256(secret.encode()).digest()):
            st.session_state.auth_ok = True
            st.rerun()
        st.error("비밀번호가 맞지 않습니다.")
    st.stop()


st.markdown(CSS, unsafe_allow_html=True)
check_password()
app, docs, server_usage, index, sys_info = load_app()
for k, v in (("msgs", []), ("hist", []), ("pending", None), ("role", None)):
    st.session_state.setdefault(k, v)
if "usage" not in st.session_state:  # 이 브라우저 세션에서 쓴 API 비용만 따로 센다(다른 사용자와 섞이지 않음)
    st.session_state.usage = Usage(app.cfg)
session_usage = st.session_state.usage

with st.sidebar:
    st.markdown("## 검색 범위")
    role = st.selectbox("역할 (데모)", list(app.cfg.roles), index=0)
    if st.session_state.role != role:
        st.session_state.msgs, st.session_state.hist, st.session_state.pending = [], [], None
        st.session_state.role = role
    st.markdown('<div class="hint">역할마다 볼 수 있는 부서 폴더가 정해져 있습니다. 실제 서비스에서는 로그인 정보로 정합니다.</div>',
                unsafe_allow_html=True)
    role_depts = app.cfg.roles.get(role)
    visible = docs if role_depts is None else docs[docs["dept"].isin(role_depts)]
    folders = st.multiselect("부서 폴더", sorted(visible["dept"].unique()), placeholder="전체 부서", key=f"folders-{role}")
    exts = st.multiselect("파일 형식", sorted(visible["ext"].unique()), placeholder="전체 형식", key=f"exts-{role}")
    current_only = st.toggle("최신본만 보기", value=False)
    st.markdown('<div class="hint">꺼 두어도 최신본이 먼저 나오고, 버전 비교 질문에만 구버전이 함께 나옵니다.</div>', unsafe_allow_html=True)
    use_history = st.toggle("앞 대화 이어서 묻기", value=True)
    st.markdown('<div class="hint">"그럼 이전 버전은?"처럼 짧게 물어도 앞 질문을 반영해 찾습니다.</div>', unsafe_allow_html=True)
    st.markdown("## 패턴으로 찾기")
    cols = st.columns(2)
    for n, (label, q) in enumerate(QUICK.items()):
        cols[n % 2].button(label, key=f"quick-{label}", on_click=ask, args=(q,), width="stretch")
    st.markdown("## 대화")
    if st.button("새 대화 시작", width="stretch", disabled=not st.session_state.msgs):
        st.session_state.msgs, st.session_state.hist = [], []
        st.rerun()
    n_units = int(app.searcher.chunks["dept"].isin(role_depts).sum()) if role_depts is not None else len(app.searcher.chunks)
    tuned = sys_info.get("tuned")
    setup = "자동 최적화 설정" + (f" ({tuned['saved_at']})" if tuned and tuned.get("saved_at") else "") if tuned else "기본 설정"
    rr = sys_info.get("reranker") or ("미사용(GPU 없음)" if sys_info.get("reranker_wanted") else "미사용")
    st.markdown(f'<div class="side-foot">문서 {len(visible)}개, 검색 단위 {n_units:,}개<br>'
                f'이번 세션 API 비용 ${session_usage.cost():.4f}<br>'
                f'<span class="dim">서버 전체 누적 ${server_usage.cost():.4f} (모든 사용자 합계)</span><br>'
                f'<span class="dim">{html.escape(setup)} · 리랭커 {html.escape(str(rr))}</span></div>', unsafe_allow_html=True)
    with st.expander("볼 수 있는 문서 목록"):
        st.dataframe(visible[["doc_id", "status"]].rename(columns={"doc_id": "문서", "status": "적재 상태"}),
                     hide_index=True, width="stretch")

filters = {k: v for k, v in {"folders": folders, "exts": exts, "current_only": current_only}.items() if v} or None
scope = []
if folders:
    scope.append(f"<b>{html.escape(', '.join(folders))}</b> 폴더")
if exts:
    scope.append(f"<b>{html.escape(', '.join(exts))}</b> 파일")
if current_only:
    scope.append("<b>최신본</b>만")
if app.cfg.roles.get(role) is not None:
    scope.insert(0, f"<b>{html.escape(role)}</b> 역할")

st.markdown('<div class="brand"><div class="wm">찾다</div><div class="tag">사내 문서에서 근거와 함께 답을 찾습니다</div></div>', unsafe_allow_html=True)
st.markdown(f'<div class="scope">검색 범위: {" / ".join(scope) if scope else "<b>전체 문서</b>"}</div>', unsafe_allow_html=True)


def query_words(q):
    return sorted({w for w in kiwi_tokens(q) + q.split() if len(w) >= 2}, key=len, reverse=True)


def hl(text, words=(), pattern=None, limit=None):
    text = " ".join(str(text or "").split())
    if limit and len(text) > limit:
        text = text[:limit] + "…"
    rx = compile_user(pattern) if pattern else (re.compile("|".join(map(re.escape, words)), re.I) if words else None)
    if rx is None:
        return html.escape(text)
    out, last = [], 0
    for m in rx.finditer(text):
        if not m.group(0).strip():
            continue
        out += [html.escape(text[last:m.start()]), f"<mark>{html.escape(m.group(0))}</mark>"]
        last = m.end()
    out.append(html.escape(text[last:]))
    return "".join(out)


def row_text(block, i):
    cells, hdr = _cells(block["lines"][i]), block.get("header") or []
    return ", ".join(f"{h}: {v}" for h, v in zip(hdr, cells) if v) if hdr else " | ".join(cells)


def evidence_text(loc, limit=3):
    b = index.blocks[loc["doc_id"]][loc["block"]]
    parts = [row_text(b, i) if b["kind"] == "table" else b["lines"][i] for i in loc["lines"][:limit]]
    more = len(loc["lines"]) - limit
    return " / ".join(parts) + (f" (외 {more}줄)" if more > 0 else "")


def build_cards(r):
    words = query_words(r.get("search_query") or r.get("query") or "")
    regex = "regex_matches" in r
    pattern = r.get("pattern") if regex else None
    ctx, hits = r.get("context") or [], r.get("hits") or []
    cards, used_chunks, used_docs = [], set(), set()
    if not regex and r.get("answerable"):
        for k in r.get("sources_used", []):
            if not 1 <= k <= len(ctx) or ctx[k - 1]["chunk_id"] in used_chunks:
                continue
            h = ctx[k - 1]
            cits = [c for c in r.get("citations", []) if _src_no(c.get("source", "")) == k]
            uses = [re.sub(r"\s*\[S\d+\]", "", d).strip() for d in r.get("details", []) if f"[S{k}]" in d]
            cards.append({"tag": f"S{k}", "hit": h, "role": "근거", "use": uses[:2] or [r["answer"]],
                          "verified": all(c.get("verified") for c in cits) if cits else None,
                          "loc": index.locate(h["chunk_id"], quotes=[c.get("quote", "") for c in cits], words=words)})
            used_chunks.add(h["chunk_id"])
            used_docs.add(h["doc_id"])
    limit = 8 if regex else 5
    for h in hits or ctx:
        if len(cards) >= limit:
            break
        if h["doc_id"] in used_docs:
            continue
        used_docs.add(h["doc_id"])
        card = {"tag": "", "hit": h, "role": "관련", "loc": index.locate(h["chunk_id"], words=words, pattern=pattern)}
        if regex:
            card.update(role="일치", matches=[m for d, m in r["regex_matches"] if d == h["doc_id"]])
        cards.append(card)
    return cards, words, pattern


def card_html(c, words, pattern):
    h, loc = c["hit"], c["loc"]
    label, cls = STATUS.get(h.get("status"), ("", "single"))
    badge = f'<span class="badge {cls}">{label}</span>' if label else ""
    tag = f'<span class="stag">{c["tag"]}</span>' if c["tag"] else ""
    ver = " · ".join(x for x in (h.get("version"), f"시행일 {h['effective_date']}" if h.get("effective_date") else "") if x)
    rows = [("위치", html.escape(loc["where"]) if loc else "-"),
            ("근거", hl(evidence_text(loc), words, pattern, limit=320) if loc else "-")]
    if c["role"] == "근거":
        said = " / ".join(f"\"{html.escape(u.rstrip('.'))}\"" for u in c["use"])
        mark = ("" if c["verified"] is None else '<span class="okv">✓ 인용 확인</span>' if c["verified"]
                else '<span class="ngv">⚠ 인용이 원문과 다름</span>')
        rows.append(("답변", f"이 부분을 근거로 {said}라고 답했습니다.{mark}"))
    elif c["role"] == "일치":
        ms = c["matches"]
        shown = ", ".join(f"<code>{html.escape(m)}</code>" for m in ms[:4])
        rows.append(("일치", f"{len(ms)}건 {shown}" + (f" 외 {len(ms) - 4}건" if len(ms) > 4 else "")))
    else:
        rows.append(("답변", '<span class="dim">답변에는 쓰지 않은 관련 문서입니다.</span>'))
    dl = "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in rows)
    return (f'<div class="ev {cls}"><div class="head">{tag}<span class="name">{html.escape(h["doc_id"].split("/")[-1])}</span>'
            f'{badge}<span class="ver">{html.escape(ver)}</span></div><dl>{dl}</dl></div>')


@st.dialog("원문에서 보기", width="large")
def source_view(doc_id, block_no, lines, where, words, pattern):
    b = index.blocks[doc_id][block_no]
    st.markdown(f"**{html.escape(doc_id.split('/')[-1])}**")
    st.markdown(f'<div class="srchead">{html.escape(doc_id)} / {html.escape(where)}</div>', unsafe_allow_html=True)
    full = st.toggle("이 구역 전체 보기", value=False, key=f"full-{doc_id}-{block_no}")
    hits = set(lines) or {0}
    lo, hi = (0, len(b["lines"])) if full else (max(0, min(hits) - 6), min(len(b["lines"]), max(hits) + 7))
    if b["kind"] == "table":
        head = "".join(f"<th>{html.escape(x)}</th>" for x in (b.get("header") or []))
        body = "".join(
            f'<tr class="{"hit" if i in hits else ""}"><td class="no">{i + 1}</td>'
            + "".join(f"<td>{hl(v, words, pattern)}</td>" for v in _cells(b["lines"][i])) + "</tr>"
            for i in range(lo, hi))
        cap = f'<div class="srchead">{html.escape(b["caption"])}</div>' if b.get("caption") else ""
        st.markdown(f'{cap}<div class="srcwrap"><table class="srct"><thead><tr><th>행</th>{head}</tr></thead>'
                    f"<tbody>{body}</tbody></table></div>", unsafe_allow_html=True)
    else:
        rows = [f'<div class="gap">위로 {lo}줄 더 있음</div>'] if lo else []
        rows += [f'<div class="ln{" hit" if i in hits else ""}"><span class="no">{i + 1}</span>'
                 f"<span>{hl(b['lines'][i], words, pattern)}</span></div>" for i in range(lo, hi)]
        if hi < len(b["lines"]):
            rows.append(f'<div class="gap">아래로 {len(b["lines"]) - hi}줄 더 있음</div>')
        st.markdown(f'<div class="src">{"".join(rows)}</div>', unsafe_allow_html=True)
    try:
        path = resolve(app.cfg.data_dir, doc_id)
    except FileNotFoundError:
        st.caption("원본 파일을 찾지 못했습니다. data 폴더에 파일이 있는지 확인하세요.")
    else:
        st.download_button("원본 파일 받기", data=path.read_bytes(), file_name=path.name, key=f"dl-{doc_id}")


def show_cards(r, key):
    cards, words, pattern = build_cards(r)
    has_evidence = any(c["role"] == "근거" for c in cards)
    other = "함께 찾은 문서" if has_evidence else ("관련 문서" if r.get("answerable") else "참고용 검색 결과 (답변 근거 아님)")
    for role, title in (("근거", "답변 근거"), ("일치", "패턴이 들어 있는 문서"), ("관련", other)):
        group = [c for c in cards if c["role"] == role]
        if not group:
            continue
        folded = role == "관련" and has_evidence
        box = st.expander(f"{title} {len(group)}건") if folded else st.container()
        with box:
            if not folded:
                st.markdown(f'<div class="docs-title">{title} {len(group)}건</div>', unsafe_allow_html=True)
            for i, c in enumerate(group):
                st.markdown(card_html(c, words, pattern), unsafe_allow_html=True)
                loc = c["loc"]
                if loc and st.button("원문에서 보기", key=f"src-{key}-{role}-{i}", type="tertiary"):
                    source_view(loc["doc_id"], loc["block"], loc["lines"], loc["where"], words, pattern)


def answer_md(r):
    lines = [f"**답변** {_md(r['answer'])}"]
    if r.get("details"):
        lines += ["", "**세부 내용**"] + [f"- {_md(d)}" for d in r["details"]]
    if r.get("caveats"):
        lines += ["", f"**참고** {_md(r['caveats'])}"]
    if r.get("ocr_warning"):
        lines += ["", f"**OCR 확인 필요** {_md(r['ocr_warning'])}"]
    if r.get("answerable") and r.get("quote_verified") == 0 and "regex_matches" not in r:
        lines += ["", "_원문에서 근거를 확인하지 못했습니다. 아래 근거 문서를 직접 확인하세요._"]
    return "\n".join(lines)


def show_result(r, key):
    if r.get("search_query") and r["search_query"] != r.get("query"):
        st.markdown(f'<div class="rewrite">앞 대화를 반영해 "{html.escape(r["search_query"])}"(으)로 찾았습니다.</div>',
                    unsafe_allow_html=True)
    for wrong, right in r.get("suggestions", []):
        st.info(f"'{wrong}'은(는) 문서에 없는 표현입니다. 오타라면 아래 버튼으로 다시 찾아보세요.")
        st.button(f"'{right}'(으)로 다시 찾기", key=f"sg-{key}-{wrong}", on_click=ask,
                  args=(re.sub(re.escape(wrong), right, r["query"], flags=re.I),))
    st.markdown(answer_md(r))
    chips = [ROUTE_LABEL.get(r["route"], r["route"]), f"검색 {r['search_sec']:.2f}초", f"전체 {r['total_sec']:.1f}초"]
    qv = r.get("quote_verified")
    chip_html = "".join(f"<span>{c}</span>" for c in chips)
    if qv is not None:
        chip_html += f'<span class="{"" if qv >= 1 else "warn"}">인용 원문 확인 {qv:.0%}</span>'
    st.markdown(f'<div class="meta">{chip_html}</div>', unsafe_allow_html=True)
    show_cards(r, key)


for n, m in enumerate(st.session_state.msgs):
    with st.chat_message(m["role"]):
        if m.get("res"):
            show_result(m["res"], n)
        else:
            st.markdown(_md(m["content"]))

if not st.session_state.msgs:
    st.markdown('<div class="empty"><h3>무엇을 찾을까요?</h3>'
                '<p>궁금한 점을 문장으로 묻거나, 키워드나 문서 번호를 넣어 보세요.<br>'
                '답변마다 근거 문서와 원문 위치가 함께 나옵니다.</p></div>', unsafe_allow_html=True)
    cols = st.columns(2)
    for n, (ex, kind) in enumerate(EXAMPLES):
        cols[n % 2].button(f"{ex}", key=f"ex-{n}", help=kind, on_click=ask, args=(ex,), width="stretch")

q = st.chat_input("질문, 키워드, 문서 번호를 입력하세요") or st.session_state.pending
if q:
    st.session_state.pending = None
    st.session_state.msgs.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(_md(q))
    with st.chat_message("assistant"):
        with st.spinner("관련 문서를 찾고 답변을 정리하고 있습니다"):
            try:
                with server_usage.track(session_usage):
                    res = app.ask(q, history=st.session_state.hist if use_history else [], filters=filters, role=role)
            except Exception as e:
                st.session_state.msgs.pop()
                st.error(friendly_error(e))
                st.stop()
    st.session_state.hist += [{"role": "user", "content": q}, {"role": "assistant", "content": app.memory_text(res)}]
    st.session_state.msgs.append({"role": "assistant", "content": res["answer"], "res": res})
    st.rerun()
