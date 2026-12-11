"""OCR 결과의 읽기 순서 복원

EasyOCR은 글자 상자만 돌려주므로 줄을 다시 만들어야 한다. 단순히 y좌표로 줄을 묶으면 조직도처럼
여러 단(열)이 나란히 있는 이미지에서 서로 다른 단의 글자가 한 줄로 이어 붙고, 같은 상자 안의
'팀 이름'과 '팀장·인원'이 다른 줄로 갈라진다.

여기서는 두 가지 단서로 단을 나눈다.
1. 테두리 상자(frame): 이미지에서 닫힌 사각형을 찾아, 그 안의 글자는 하나의 덩어리로 묶는다.
2. 재귀 XY-cut: 덩어리(상자·글자) 사이의 빈 띠를 찾아 가장 넓은 띠부터 자른다.
   - 가로로 자르기(위/아래)는 언제나 허용한다.
   - 세로로 자르기(왼/오른쪽 단)는 상자끼리 떨어져 있을 때, 또는 테두리 없는 글자라면
     '넓은 여백 열 + 양쪽 모두 여러 줄 + 양쪽 줄 높이가 어긋남'일 때만 허용한다.
     영수증·표처럼 왼쪽 항목과 오른쪽 값이 같은 높이에 짝지어 있으면 한 줄로 유지한다.
"""
from statistics import median

# ---------- 기본 도형 ----------


def boxes_from_easyocr(res):
    """EasyOCR readtext(detail=1) 결과 → [{x0,y0,x1,y1,text,conf}]"""
    out = []
    for box, text, conf in res:
        xs = [float(p[0]) for p in box]
        ys = [float(p[1]) for p in box]
        if not str(text).strip():
            continue
        out.append({"x0": min(xs), "y0": min(ys), "x1": max(xs), "y1": max(ys), "text": str(text), "conf": float(conf)})
    return out


def _h(b):
    return b["y1"] - b["y0"]


def _cy(b):
    return (b["y0"] + b["y1"]) / 2


def group_lines(items, tol=0.6):
    """y 중심이 가까운 항목을 한 줄로 묶는다(기존 방식). items는 x0,y0,x1,y1을 가진 dict."""
    lines, cur, cur_y, cur_h = [], [], None, 0.0
    for it in sorted(items, key=lambda b: (_cy(b), b["x0"])):
        y, h = _cy(it), _h(it)
        if cur and abs(y - cur_y) > max(cur_h, h) * tol:
            lines.append(sorted(cur, key=lambda b: b["x0"]))
            cur = []
        if not cur:
            cur_y, cur_h = y, h
        cur.append(it)
    if cur:
        lines.append(sorted(cur, key=lambda b: b["x0"]))
    return lines


def _bbox(items):
    return (min(i["x0"] for i in items), min(i["y0"] for i in items),
            max(i["x1"] for i in items), max(i["y1"] for i in items))


# ---------- 테두리 상자 찾기 ----------


def detect_frames(image, text_h=20.0):
    """이미지 바이트에서 닫힌 사각형(상자 안쪽 영역) 목록을 찾는다. OpenCV가 없거나 실패하면 빈 목록."""
    try:
        import cv2
        import numpy as np
        arr = np.frombuffer(image, np.uint8) if isinstance(image, (bytes, bytearray)) else None
        img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE) if arr is not None else None
        if img is None:
            return []
        H, W = img.shape[:2]
        _, bw = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        length = max(int(text_h * 1.5), 15)
        horiz = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (length, 1)))
        vert = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, length)))
        grid = cv2.dilate(cv2.bitwise_or(horiz, vert), cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
        contours, hier = cv2.findContours(grid, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hier is None:
            return []
        frames = []
        for c, h in zip(contours, hier[0]):
            if h[3] == -1:  # 바깥 윤곽선은 제외하고 '구멍'(상자 안쪽)만 쓴다
                continue
            x, y, w, hh = cv2.boundingRect(c)
            if w < text_h * 1.5 or hh < text_h * 1.0 or w * hh > 0.5 * W * H:
                continue
            if cv2.contourArea(c) < 0.8 * w * hh:
                continue
            frames.append((float(x), float(y), float(x + w), float(y + hh)))
        return frames
    except Exception:
        return []


def _inside(b, f, pad=3.0):
    cx, cy = (b["x0"] + b["x1"]) / 2, _cy(b)
    return f[0] - pad <= cx <= f[2] + pad and f[1] - pad <= cy <= f[3] + pad


def _area(f):
    return (f[2] - f[0]) * (f[3] - f[1])


# ---------- 덩어리(atom) ----------


def _make_atoms(boxes, frames):
    """글자를 가장 작은 상자에 배정해 상자 덩어리를 만들고, 상자 밖 글자는 낱개 덩어리로 둔다.
    글자 상자를 품은 다른 상자를 다시 품은 바깥 상자(페이지 테두리 등)는 쓰지 않는다."""
    frames = sorted(set(frames), key=_area)
    owner = {}
    for i, b in enumerate(boxes):
        for n, f in enumerate(frames):
            if _inside(b, f):
                owner[i] = n
                break
    used = set(owner.values())
    nested = {n for n in used for m in used if m != n and _area(frames[m]) < _area(frames[n])
              and frames[n][0] <= frames[m][0] and frames[n][1] <= frames[m][1]
              and frames[n][2] >= frames[m][2] and frames[n][3] >= frames[m][3]}
    groups, atoms = {}, []
    for i, b in enumerate(boxes):
        n = owner.get(i)
        if n is None or n in nested:
            atoms.append({"kind": "word", "items": [b], **dict(zip(("x0", "y0", "x1", "y1"), _bbox([b])))})
        else:
            groups.setdefault(n, []).append(b)
    for n, items in groups.items():
        f = frames[n]
        atoms.append({"kind": "frame", "items": items, "x0": f[0], "y0": f[1], "x1": f[2], "y1": f[3]})
    return atoms


def _gaps(atoms, axis):
    """axis='y'면 위아래 빈 띠, 'x'면 좌우 빈 띠: [(시작, 끝)]"""
    a0, a1 = ("y0", "y1") if axis == "y" else ("x0", "x1")
    spans = sorted((t[a0], t[a1]) for t in atoms)
    out, end = [], spans[0][1]
    for s, e in spans[1:]:
        if s > end:
            out.append((end, s))
        end = max(end, e)
    return out


def _rows(atoms, med_h):
    return group_lines(atoms) if atoms else []


def _misaligned(left_rows, right_rows, med_h):
    """두 단의 줄 높이가 얼마나 어긋나는지(짝 없는 줄 비율, 줄이 적은 쪽 기준)."""
    ly = [_cy({"y0": min(t["y0"] for t in r), "y1": max(t["y1"] for t in r)}) for r in left_rows]
    ry = [_cy({"y0": min(t["y0"] for t in r), "y1": max(t["y1"] for t in r)}) for r in right_rows]
    small, big = (ly, ry) if len(ly) <= len(ry) else (ry, ly)
    if not small:
        return 1.0
    lone = sum(1 for y in small if not any(abs(y - z) <= 0.35 * med_h for z in big))
    return lone / len(small)


def _valid_vcut(atoms, gap, med_h, region_w):
    g0, g1 = gap
    left = [a for a in atoms if a["x1"] <= g0]
    right = [a for a in atoms if a["x0"] >= g1]
    if not left or not right:
        return False
    if all(a["kind"] == "frame" for a in atoms):
        return (g1 - g0) >= 0.5 * med_h  # 표 칸처럼 맞붙은 상자는 같은 행으로 둔다
    if (g1 - g0) < 1.0 * med_h:
        return False
    lr, rr = _rows(left, med_h), _rows(right, med_h)
    if len(lr) < 3 or len(rr) < 3:
        return False
    lw = max(a["x1"] for a in left) - min(a["x0"] for a in left)
    rw = max(a["x1"] for a in right) - min(a["x0"] for a in right)
    if min(lw, rw) < 0.25 * region_w:
        return False
    return _misaligned(lr, rr, med_h) >= 0.3


def _xy_cut(atoms, med_h, depth=0):
    if len(atoms) <= 1 or depth > 200:
        return [atoms]
    x0, x1 = min(a["x0"] for a in atoms), max(a["x1"] for a in atoms)
    hgaps = _gaps(atoms, "y")
    vgaps = [g for g in _gaps(atoms, "x") if _valid_vcut(atoms, g, med_h, x1 - x0)]
    if hgaps:
        # 맨 위 띠가 '한 줄짜리'(안에서 단을 나눌 수 없음)면 먼저 떼어 낸다: 제목·머리글·표의 한 행.
        # 이렇게 하지 않으면 가운데 정렬된 좁은 제목 옆의 빈 열을 단 경계로 착각해 제목보다 왼쪽 단을 먼저 읽는다.
        g0, g1 = hgaps[0]
        top = [a for a in atoms if a["y1"] <= g0]
        rest = [a for a in atoms if a["y0"] >= g1]
        if top and rest and len(top) + len(rest) == len(atoms):
            tw = max(a["x1"] for a in top) - min(a["x0"] for a in top)
            own_cut = any(_valid_vcut(top, g, med_h, tw) for g in (_gaps(top, "x") if len(top) > 1 else []))
            # 영역 전체의 단 경계가 이 띠를 가로지르면(양쪽 단에 글자가 있으면) 떼어 내지 않는다
            spans_gutter = any(any(a["x1"] <= g[0] for a in top) and any(a["x0"] >= g[1] for a in top) for g in vgaps)
            if not own_cut and not spans_gutter:
                return [top] + _xy_cut(rest, med_h, depth + 1)
    cands = [(g[1] - g[0], 1, "y", g) for g in hgaps]
    cands += [(g[1] - g[0], 0, "x", g) for g in vgaps]
    if not cands:
        return [atoms]
    _, _, axis, (g0, g1) = max(cands, key=lambda c: (c[0], c[1]))  # 넓은 띠 우선, 같으면 가로 자르기
    k0, k1 = ("y0", "y1") if axis == "y" else ("x0", "x1")
    first = [a for a in atoms if a[k1] <= g0]
    second = [a for a in atoms if a[k0] >= g1]
    if not first or not second or len(first) + len(second) != len(atoms):
        return [atoms]
    return _xy_cut(first, med_h, depth + 1) + _xy_cut(second, med_h, depth + 1)


def _frame_text(items):
    return " ".join(" ".join(b["text"] for b in ln) for ln in group_lines(items))


def _leaf_lines(atoms):
    """잘리지 않은 덩어리 묶음을 줄로 만든다. 상자는 안의 글자를 한 줄로 합친 뒤 한 단위로 취급한다."""
    units = []
    for a in atoms:
        if a["kind"] == "frame":
            units.append({"x0": a["x0"], "y0": a["y0"], "x1": a["x1"], "y1": a["y1"], "text": _frame_text(a["items"])})
        else:
            units.extend(a["items"])
    return [" ".join(u["text"] for u in ln) for ln in group_lines(units)]


def assemble(res, image=None, low_conf=0.5, use_frames=True, frames=None):
    """EasyOCR 결과(+원본 이미지)를 읽기 순서대로 이어 붙인 텍스트와 신뢰도 낮은 글자 목록으로 만든다.
    frames를 직접 주면 이미지에서 상자를 찾지 않는다(테스트용)."""
    boxes = boxes_from_easyocr(res)
    low = [(b["text"], round(b["conf"], 3)) for b in sorted(boxes, key=lambda b: (_cy(b), b["x0"]))
           if b["conf"] < low_conf and b["text"].strip()]
    if not boxes:
        return {"text": "", "low": low, "frames": 0}
    med_h = median(_h(b) for b in boxes) or 1.0
    if frames is None:
        frames = detect_frames(image, med_h) if (use_frames and image is not None) else []
    atoms = _make_atoms(boxes, frames)
    lines = [ln for leaf in _xy_cut(atoms, med_h) for ln in _leaf_lines(leaf)]
    return {"text": "\n".join(ln for ln in lines if ln.strip()), "low": low,
            "frames": sum(a["kind"] == "frame" for a in atoms)}


def assemble_naive(res, low_conf=0.5):
    """비교용: y좌표만으로 줄을 묶는 이전 방식"""
    boxes = boxes_from_easyocr(res)
    lines = [" ".join(b["text"] for b in ln) for ln in group_lines(boxes)]
    low = [(b["text"], round(b["conf"], 3)) for b in sorted(boxes, key=lambda b: (_cy(b), b["x0"]))
           if b["conf"] < low_conf and b["text"].strip()]
    return {"text": "\n".join(lines), "low": low, "frames": 0}
