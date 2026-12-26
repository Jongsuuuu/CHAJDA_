"""아키텍처 다이어그램 생성"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

FONT = Path(__file__).parent / "fonts"
for f in ("NanumGothic-Regular.ttf", "NanumGothic-Bold.ttf"):
    font_manager.fontManager.addfont(str(FONT / f))
plt.rcParams["font.family"] = "NanumGothic"

W, H = 16, 23
fig, ax = plt.subplots(figsize=(W, H), dpi=150)
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

PAL = {
    "src": ("#F4F1EA", "#B9B2A1", "#4A4436"), "ing": ("#E6F4EE", "#7DBFA2", "#1E6B4B"),
    "idx": ("#EAF0FB", "#8AA7DB", "#284B8F"), "qry": ("#EFEAFB", "#A592DB", "#4B358F"),
    "gen": ("#FCEFE6", "#E0A47E", "#8A4519"), "eval": ("#F7F7F7", "#A8A8A8", "#333333"), "tune": ("#FFF8E1", "#E0B84F", "#7A5A00"),
}


def layer(y, h, key, title, sub):
    bg, ed, tc = PAL[key]
    ax.add_patch(FancyBboxPatch((0.3, y), W - 0.6, h, boxstyle="round,pad=0.02,rounding_size=0.18",
                                fc=bg, ec=ed, lw=1.6))
    ax.text(0.65, y + h - 0.38, title, fontsize=15.5, fontweight="bold", color=tc, va="center")
    ax.text(0.65, y + h - 0.78, sub, fontsize=10.5, color=tc, va="center")


def box(x, y, w, h, title, lines=(), key="ing", fs=11.5):
    _, ed, tc = PAL[key]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.1", fc="white", ec=ed, lw=1.3))
    ax.text(x + w / 2, y + h - 0.32, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc)
    for i, l in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.68 - i * 0.33, l, ha="center", va="center", fontsize=9.3, color="#333")


def arrow(x1, y1, x2, y2, label=None, color="#555"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=16, lw=1.5, color=color))
    if label:
        ax.text((x1 + x2) / 2 + 0.12, (y1 + y2) / 2, label, fontsize=9.5, color=color, va="center")


ax.text(W / 2, H - 0.45, "찾다 (CHAJDA) 시스템 아키텍처", ha="center", fontsize=21, fontweight="bold", color="#222")
ax.text(W / 2, H - 0.92, "사내 비정형 문서 하이브리드 검색 · 근거 기반 답변 · 정량 평가", ha="center", fontsize=12, color="#555")

cur = [H - 1.3]


def next_layer(h, key, title, sub, last=False):
    y = cur[0] - h
    layer(y, h, key, title, sub)
    if not last:
        arrow(W / 2, y, W / 2, y - 0.36)
    cur[0] = y - 0.42
    return y, y + h - 1.05


y, top = next_layer(2.15, "src", "원천 문서", "Google Drive  /MyDrive/CHAJDA/data/  (부서 폴더 11개 · 문서 52개)")
fmts = [("PDF", "본문·표"), ("스캔 PDF", "텍스트 레이어 없음"), ("DOCX", "회의록·양식"), ("PPTX", "발표·제품소개"),
        ("XLSX", "다중 시트"), ("CSV", "인코딩·구분자 판별"), ("JSON", "프로젝트 현황"), ("MD / TXT", "보고서·규정"), ("PNG", "영수증·조직도")]
bw = (W - 1.2 - 0.12 * 8) / 9
for i, (t_, s) in enumerate(fmts):
    box(0.6 + i * (bw + 0.12), top - 0.9, bw, 0.9, t_, [s], key="src", fs=10.5)

y, top = next_layer(3.45, "ing", "① 적재 (chajda/ingest.py · parsers.py · chunking.py)",
                    "크기·수정 시각 → MD5로 신규·변경·삭제 판별 · 깨진 적재 파일은 스스로 복구")
bh = 2.15
box(0.6, top - bh, 3.4, bh, "증분 동기화", ["신규·변경·삭제만 재처리", "청킹 설정만 바뀌면 재파싱 없음", "손상 감지 · 원자적 저장", "manifest 불일치 자동 치유"], "ing")
box(4.25, top - bh, 5.0, bh, "포맷별 파서", ["PDF: 표 영역 본문 제외(중복 없음)", "OCR: 테두리 상자·XY-cut 단 복원",
                                            "XLSX 수식 계산 · 병합 셀 · CSV 구분자", "DOCX/PPTX 병합 셀·그룹 도형·차트"], "ing")
box(9.5, top - bh, 3.3, bh, "구조 기반 청킹", ["섹션 단위(기본 700자) / 겹침", "표는 N행 단위 + 헤더 반복",
                                              "[파일 > 제목 (위치) 시행일]", "크기·접두어: 자동 최적화"], "ing")
box(13.05, top - bh, 2.35, bh, "저장", ["sections.parquet", "chunks.parquet", "docs.parquet"], "ing")
for x1, x2 in ((4.0, 4.25), (9.25, 9.5), (12.8, 13.05)):
    arrow(x1, top - bh / 2, x2, top - bh / 2)

y, top = next_layer(2.55, "idx", "② 인덱스 (chajda/retrievers.py · embedders.py)",
                    "청크 하나를 네 가지 방식으로 색인 · 임베딩은 SQLite 캐시로 재호출 방지")
bh = 1.3
box(0.6, top - bh, 3.55, bh, "BM25", ["Kiwi 형태소 토큰", "(명사·어근·영문·숫자·코드)"], "idx")
box(4.35, top - bh, 3.55, bh, "Fuzzy", ["어휘 사전 + 자모(NFD) 비교", "rapidfuzz · 임계값 80"], "idx")
box(8.1, top - bh, 3.55, bh, "Regex", ["질의 패턴을 청크 본문에 매칭", "(상위 k개가 아닌 전체 매칭 반환)"], "idx")
box(11.85, top - bh, 3.55, bh, "Dense", ["OpenAI 또는 로컬(bge-m3) 임베딩", "FAISS IndexFlatIP · 캐시"], "idx")

y, top = next_layer(4.75, "qry", "③ 검색 (chajda/router.py · pipeline.py)", "질의 유형별로 리트리버 가중치를 바꿔 RRF로 융합한 뒤 버전·범위를 반영")
bh = 1.8
box(0.6, top - bh, 3.6, bh, "라우터", ["규칙 기반 (기본) / LLM 기반", "keyword · question · regex", "\"전화번호 들어간 문서\" → 패턴"], "qry")
box(4.5, top - bh, 5.6, bh, "가중 RRF 융합", ["keyword: BM25 · Fuzzy · Dense", "question: BM25 · Dense",
                                                       "k·가중치는 자동 최적화로 결정"], "qry")
box(10.4, top - bh, 5.0, bh, "리랭커 (GPU)", ["Cross-Encoder", "BAAI/bge-reranker-v2-m3", "사용 여부·후보 수: 자동 최적화"], "qry")
arrow(4.2, top - bh / 2, 4.5, top - bh / 2); arrow(10.1, top - bh / 2, 10.4, top - bh / 2)
top2, bh2 = top - bh - 0.25, 1.3
box(0.6, top2 - bh2, 4.75, bh2, "버전 인식", ["같은 문서군에서 최신 확정본 우선", "비교 질문이면 구버전·초안도 유지"], "qry")
box(5.6, top2 - bh2, 4.75, bh2, "검색 범위 필터", ["부서 폴더 · 파일 형식", "구버전·초안 숨기기"], "qry")
box(10.6, top2 - bh2, 4.8, bh2, "사용자 보조", ["오타 교정 제안 (\"혹시 ○○?\")", "문서별 결과 + 강조 발췌 · 후속 질문 재작성"], "qry")

y, top = next_layer(2.15, "gen", "④ 답변 (chajda/generator.py · llm.py)", "gpt-4.1-mini · 구조화 출력(JSON 스키마) · 병렬 호출 · 재시도·캐시·비용 집계")
bh = 0.92
box(0.6, top - bh, 7.25, bh, "근거 기반 생성 규칙", ["[S#] 인용 + 원문 검증 · 근거 없으면 거부 · 최신 확정본 우선"], "gen")
box(8.15, top - bh, 7.25, bh, "출력 (정규식 질의는 LLM 없이 매칭 결과)", ["결론 · 세부 내용 · 근거 인용(✓/⚠) · 참고사항"], "gen")
arrow(7.85, top - bh / 2, 8.15, top - bh / 2)

y, top = next_layer(2.55, "tune", "⑤ 자동 최적화 (chajda/tuning.py → artifacts/tuned_config.json)",
                    "파이프라인 순서로 단계별 후보 비교 · 노트북과 앱이 같은 설정 파일로 시스템을 구성")
bh = 1.3
box(0.6, top - bh, 4.9, bh, "결정 규칙", ["부트스트랩 CI + 순열 검정(Holm)", "동등하면 비용 낮은 쪽 · 같으면 현재 값"], "tune")
box(5.75, top - bh, 4.9, bh, "안전장치", ["보조 지표 하락 금지", "파싱·청킹 변경은 답변 점수로 재확인"], "tune")
box(10.9, top - bh, 4.5, bh, "검증", ["선택 안정성 · 반분 교차검증", "보류 세트(바꿔 쓴 질문)"], "tune")

y, top = next_layer(2.55, "eval", "⑥ 평가 · 인터페이스 (chajda/evaluation.py · experiments.py · app.py)",
                    "평가셋 100문항 (키워드·정규식·의미·표·다문서·OCR·오타·버전충돌·인젝션·답없음) + LLM 바꿔 쓰기 보류 세트", last=True)
bh = 1.3
box(0.6, top - bh, 4.9, bh, "검색 평가", ["Hit@k · Recall@k · MRR · nDCG", "짝지은 부트스트랩 CI · 구성 요소 제거"], "eval")
box(5.75, top - bh, 4.9, bh, "답변 평가 (LLM 채점: gpt-4.1)", ["정확성 · 충실성 · 핵심 사실 포함률", "인용 적중 · 답변 거부 정확도"], "eval")
box(10.9, top - bh, 4.5, bh, "실행 환경", ["Colab 노트북 (results/ 자동 저장)", "Streamlit · 세션별 비용 표시"], "eval")
ax.set_ylim(cur[0] + 0.2, H)

out = sys.argv[1] if len(sys.argv) > 1 else "architecture.png"
plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
print("saved", out)
