"""노트북을 외부 API 없이 끝까지 돌려 보는 스모크 실행 (개발용)

    python dev/smoke_notebook.py [작업 폴더]

- openai.OpenAI를 tests/fakes.py의 FakeOpenAI로 바꿔 API를 부르지 않는다(답변·점수는 의미 없음, 흐름만 확인).
- 프로젝트를 작업 폴더에 복사해 실행하므로 원본 artifacts/results를 건드리지 않는다.
- Colab 전용 셀(드라이브·pip·Streamlit·input 루프)은 건너뛰거나 매직 줄만 지운다.
"""
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
work = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/chajda_smoke")
dst = work / "CHAJDA"
if dst.exists():
    shutil.rmtree(dst)
shutil.copytree(SRC, dst, ignore=shutil.ignore_patterns("artifacts", "results", "__pycache__", ".pytest_cache"))
sys.path.insert(0, str(dst / "tests"))

import openai  # noqa: E402
from fakes import FakeOpenAI  # noqa: E402

openai.OpenAI = FakeOpenAI
os.environ["CHAJDA_ROOT"] = str(dst)
os.environ.setdefault("OPENAI_API_KEY", "sk-fake")
os.chdir(dst)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import IPython.display as ipd  # noqa: E402
ipd.display = lambda *a, **k: None   # 표 출력은 생략

SKIP = ("streamlit run", "input(\"질문", "pkill")
nb = json.loads((dst / "CHAJDA.ipynb").read_text(encoding="utf-8"))
ns = {"__name__": "__main__"}
t_all = time.perf_counter()
for n, cell in enumerate(nb["cells"]):
    if cell["cell_type"] != "code":
        continue
    src = "".join(cell["source"])
    if any(k in src for k in SKIP):
        print(f"[{n:02d}] 건너뜀")
        continue
    src = "\n".join(ln for ln in src.split("\n") if not ln.lstrip().startswith(("%", "!")))
    t0 = time.perf_counter()
    try:
        exec(compile(src, f"<cell {n}>", "exec"), ns)
    except Exception:
        print(f"[{n:02d}] 실패\n{src[:300]}\n")
        traceback.print_exc()
        sys.exit(1)
    print(f"[{n:02d}] 완료 {time.perf_counter() - t0:.1f}초")
print(f"전체 {time.perf_counter() - t_all:.0f}초")
print("결과 파일:", sorted(p.name for p in (dst / "results").glob("*")))
