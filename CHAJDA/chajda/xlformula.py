"""저장된 계산값이 없는 엑셀 수식 셀을 계산하는 작은 평가기

openpyxl로 만든 파일이나 엑셀에서 '저장 시 다시 계산'이 꺼진 파일은 수식 셀에 계산값이 없다.
data_only=True로 읽으면 이런 셀이 빈 칸(None)이 되어 내용이 조용히 사라진다.
사내 문서에서 흔한 수식(사칙연산, 셀·범위 참조, SUM·AVERAGE·MIN·MAX·COUNT·ROUND·IF 등)만 지원하고,
지원하지 않는 수식은 FormulaError를 내서 호출 쪽이 수식 원문을 대신 보여 주게 한다. eval은 쓰지 않는다.
"""
import math
import re

from openpyxl.utils.cell import column_index_from_string, coordinate_from_string, get_column_letter


class FormulaError(Exception):
    pass


_TOKEN = re.compile(r"""
    (?P<ws>\s+)
  | (?P<str>"(?:[^"]|"")*")
  | (?P<ref>(?:(?:'(?:[^']|'')+'|[^\W\d][\w.]*)!)?\$?[A-Za-z]{1,3}\$?\d+(?::\$?[A-Za-z]{1,3}\$?\d+)?)
  | (?P<num>\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)
  | (?P<func>[A-Za-z][A-Za-z0-9.]*(?=\())
  | (?P<bool>TRUE|FALSE)
  | (?P<op><>|<=|>=|[-+*/^&=<>%(),:])
""", re.X | re.I)


def _tokens(src):
    pos, out = 0, []
    while pos < len(src):
        m = _TOKEN.match(src, pos)
        if not m:
            raise FormulaError(f"해석할 수 없는 문자: {src[pos:pos + 10]!r}")
        pos = m.end()
        kind = m.lastgroup
        if kind != "ws":
            out.append((kind, m.group(kind)))
    return out


def _num(v):
    if isinstance(v, bool):
        return float(v)
    if v is None or v == "":
        return 0.0
    if isinstance(v, (int, float)):
        return float(v)
    try:
        return float(str(v).replace(",", ""))
    except ValueError:
        raise FormulaError(f"숫자가 아닌 값: {v!r}")


def _flat(args):
    for a in args:
        if isinstance(a, list):
            yield from a
        else:
            yield a


def _numbers(args):
    return [float(v) for v in _flat(args) if isinstance(v, (int, float)) and not isinstance(v, bool)]


def _round(x, n=0):
    n = int(_num(n))
    q = 10 ** n
    v = _num(x) * q
    return math.floor(abs(v) + 0.5) * (1 if v >= 0 else -1) / q  # 엑셀식 반올림(0.5는 0에서 먼 쪽)


def _average(args):
    nums = _numbers(args)
    if not nums:
        raise FormulaError("#DIV/0!")
    return sum(nums) / len(nums)


FUNCS = {
    "SUM": lambda *a: sum(_numbers(a)),
    "AVERAGE": lambda *a: _average(a),
    "MIN": lambda *a: min(_numbers(a)) if _numbers(a) else 0.0,
    "MAX": lambda *a: max(_numbers(a)) if _numbers(a) else 0.0,
    "COUNT": lambda *a: float(len(_numbers(a))),
    "COUNTA": lambda *a: float(sum(1 for v in _flat(a) if v not in (None, ""))),
    "PRODUCT": lambda *a: math.prod(_numbers(a)) if _numbers(a) else 0.0,
    "ROUND": _round,
    "ABS": lambda x: abs(_num(x)),
}


class _Parser:
    def __init__(self, tokens, resolve, sheet):
        self.t, self.i, self.resolve, self.sheet = tokens, 0, resolve, sheet

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else (None, None)

    def take(self, val=None):
        tok = self.peek()
        if tok[0] is None or (val is not None and tok[1] != val):
            raise FormulaError(f"예상치 못한 끝 또는 기호: {tok[1]!r}")
        self.i += 1
        return tok

    def parse(self):
        v = self.comparison()
        if self.i != len(self.t):
            raise FormulaError(f"남은 기호: {self.peek()[1]!r}")
        return v

    def comparison(self):
        a = self.concat()
        while self.peek()[1] in ("=", "<>", "<", ">", "<=", ">="):
            op = self.take()[1]
            b = self.concat()
            x, y = (a, b) if isinstance(a, str) or isinstance(b, str) else (_num(a), _num(b))
            a = {"=": x == y, "<>": x != y, "<": x < y, ">": x > y, "<=": x <= y, ">=": x >= y}[op]
        return a

    def concat(self):
        a = self.additive()
        while self.peek()[1] == "&":
            self.take()
            a = f"{_fmt(a)}{_fmt(self.additive())}"
        return a

    def additive(self):
        a = self.term()
        while self.peek()[1] in ("+", "-"):
            op = self.take()[1]
            b = self.term()
            a = _num(a) + _num(b) if op == "+" else _num(a) - _num(b)
        return a

    def term(self):
        a = self.power()
        while self.peek()[1] in ("*", "/"):
            op = self.take()[1]
            b = self.power()
            if op == "/" and _num(b) == 0:
                raise FormulaError("#DIV/0!")
            a = _num(a) * _num(b) if op == "*" else _num(a) / _num(b)
        return a

    def power(self):
        a = self.unary()
        while self.peek()[1] == "^":
            self.take()
            b = _num(self.unary())
            try:
                a = _num(a) ** b
            except (ZeroDivisionError, OverflowError):
                raise FormulaError("#NUM!")
            if isinstance(a, complex):
                raise FormulaError("#NUM!")
        return a

    def unary(self):
        if self.peek()[1] in ("-", "+"):
            op = self.take()[1]
            v = _num(self.unary())
            return -v if op == "-" else v
        v = self.primary()
        if self.peek()[1] == "%":
            self.take()
            v = _num(v) / 100
        return v

    def primary(self):
        kind, val = self.take()
        if kind == "num":
            return float(val)
        if kind == "str":
            return val[1:-1].replace('""', '"')
        if kind == "bool":
            return val.upper() == "TRUE"
        if kind == "ref":
            return self.resolve(val, self.sheet)
        if val == "(":
            v = self.comparison()
            self.take(")")
            return v
        if kind == "func":
            name = val.upper()
            self.take("(")
            if name in ("IF", "IFERROR"):
                return self.lazy(name)
            args = self.args()
            if name not in FUNCS:
                raise FormulaError(f"지원하지 않는 함수: {name}")
            return FUNCS[name](*args)
        raise FormulaError(f"예상치 못한 기호: {val!r}")

    def args(self):
        out = []
        if self.peek()[1] == ")":
            self.take(")")
            return out
        while True:
            out.append(self.comparison())
            if self.peek()[1] == ",":
                self.take(",")
                continue
            self.take(")")
            return out

    def lazy(self, name):
        """IF·IFERROR는 고른 쪽만 계산한다(다른 쪽 오류가 결과를 망치지 않도록)."""
        depth, parts, cur = 0, [], []
        while True:
            kind, val = self.take()
            if val == "(":
                depth += 1
            elif val == ")":
                if depth == 0:
                    parts.append(cur)
                    break
                depth -= 1
            elif val == "," and depth == 0:
                parts.append(cur)
                cur = []
                continue
            cur.append((kind, val))
        sub = lambda toks: _Parser(toks, self.resolve, self.sheet).parse() if toks else 0.0
        if name == "IF":
            if len(parts) < 2:
                raise FormulaError("IF 인자 부족")
            cond = sub(parts[0])
            cond = cond if isinstance(cond, bool) else _num(cond) != 0
            return sub(parts[1]) if cond else (sub(parts[2]) if len(parts) > 2 else False)
        try:
            return sub(parts[0])
        except FormulaError:
            return sub(parts[1]) if len(parts) > 1 else ""


def _fmt(v):
    if isinstance(v, bool):
        return "TRUE" if v else "FALSE"
    if isinstance(v, float):
        return str(int(v)) if v.is_integer() else f"{round(v, 6):g}"
    return "" if v is None else str(v)


class WorkbookEvaluator:
    """수식 워크북(data_only=False)과 값 워크북(data_only=True)을 함께 보고 셀 값을 구한다."""

    def __init__(self, wb_formula, wb_values=None, max_depth=50):
        self.wf, self.wv, self.max_depth = wb_formula, wb_values, max_depth
        self.memo, self.active = {}, set()

    def cell(self, sheet, coord):
        key = (sheet, coord.replace("$", "").upper())
        if key in self.memo:
            return self.memo[key]
        if key in self.active or len(self.active) > self.max_depth:
            raise FormulaError("순환 참조")
        if sheet not in self.wf.sheetnames:
            raise FormulaError(f"없는 시트: {sheet}")
        cached = self.wv[sheet][key[1]].value if self.wv is not None else None
        raw = self.wf[sheet][key[1]].value
        if cached is not None:
            val = cached
        elif _is_formula(raw):
            self.active.add(key)
            try:
                val = self.evaluate(_formula_text(raw), sheet)
            finally:
                self.active.discard(key)
        else:
            val = raw
        self.memo[key] = val
        return val

    def _ref(self, ref, sheet):
        if "!" in ref:
            sh, ref = ref.rsplit("!", 1)
            sheet = sh[1:-1].replace("''", "'") if sh.startswith("'") else sh
        ref = ref.replace("$", "")
        if ":" not in ref:
            return self.cell(sheet, ref)
        a, b = ref.split(":")
        (ca, ra), (cb, rb) = coordinate_from_string(a), coordinate_from_string(b)
        c0, c1 = sorted((column_index_from_string(ca), column_index_from_string(cb)))
        r0, r1 = sorted((ra, rb))
        if (c1 - c0 + 1) * (r1 - r0 + 1) > 200_000:
            raise FormulaError("범위가 너무 큼")
        return [self.cell(sheet, f"{get_column_letter(c)}{r}") for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]

    def evaluate(self, formula, sheet):
        src = formula[1:] if formula.startswith("=") else formula
        return _Parser(_tokens(src), self._ref, sheet).parse()


def _is_formula(v):
    return (isinstance(v, str) and v.startswith("=")) or type(v).__name__ in ("ArrayFormula", "DataTableFormula")


def _formula_text(v):
    return v if isinstance(v, str) else getattr(v, "text", "") or ""


def format_value(v):
    return _fmt(v)
