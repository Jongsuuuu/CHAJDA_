"""질의 라우터"""
import re

ROUTES = ("regex", "keyword", "question")

_REGEX_HINT = re.compile(r"\\[dDwWsSb]|\[[^\]]+\][+*?{]|\{\d+(,\d*)?\}|\.\*|\(\?[:=!]|^\^|\$$")
_CODE = re.compile(r"\b[A-Z]{1,4}-?\d{2,}(?:-\d+)*\b|\bE\d{4}\b|\b[A-Z]{2,}-\d{3,}\b")
_ASK = re.compile(r"(\?|알려|뭐|무엇|어떻|어떤|언제|얼마|몇|누구|어디|왜|인가|인지|나요|까요|해줘|줘$|있어|있나|되나|돼|가능|궁금)")

# ---------- 자연어 패턴 ----------
PATTERNS = {
    "전화번호": r"0\d{1,2}-\d{3,4}-\d{4}",
    "연락처": r"0\d{1,2}-\d{3,4}-\d{4}",
    "이메일": r"[\w.+-]+@[\w-]+\.[\w.-]*\w",
    "메일 주소": r"[\w.+-]+@[\w-]+\.[\w.-]*\w",
    "사업자등록번호": r"\d{3}-\d{2}-\d{5}",
    "사업자번호": r"\d{3}-\d{2}-\d{5}",
    "장애 번호": r"INC-\d{4}-\d{4}",
    "장애번호": r"INC-\d{4}-\d{4}",
    "프로젝트 번호": r"PRJ-\d{4}-\d{2}",
    "프로젝트 ID": r"PRJ-\d{4}-\d{2}",
    "오류 코드": r"\bE\d{4}\b",
    "에러 코드": r"\bE\d{4}\b",
    "자산번호": r"IT-[A-Z]{2}-\d{4}",
    "날짜": r"\d{4}-\d{2}-\d{2}",
}
_DOC = r"(문서|파일|자료)"
_AFTER_NAME = re.compile(
    r"^\s*(주소|번호)?\s*(이|가|을|를|은|는)?\s*("
    r"(들어간|들어\s*있는|포함된|포함한|포함되어\s*있는|나오는|나온|적힌|있는)\s*(모든\s*)?" + _DOC +
    r"|(목록|리스트)|(전부|모두|다)\s*(찾|뽑|추출|보여))")
_ALL_DOCS = re.compile(r"(모든|전체)\s*" + _DOC)
_EXTRACT = re.compile(r"^\s*(주소|번호)?\s*(을|를|이|가|만|들)?\s*(전부|모두|다)?\s*(찾|뽑|추출|보여|모아|나열)")
_INTERROGATIVE = re.compile(
    r"(몇(?!\s*(개|건))|얼마|어떻게|어떤|무엇|뭐|무슨|언제|누구|어디|왜|방법|기간|조치|원인|"
    r"차이|비교|며칠|인가요|인지(?!\s*(알려|보여|찾))|나요|까요|니까|궁금)")

# ---------- 버전 표현 ----------
_VNOUN = r"(버전|규정|개정판|판(?=\s|$|[?.!,]|에|엔|은|는|이|의|으로|과|와))"
_RULE_NOUN = r"(규정|기준|정책|지침|규칙|내용|횟수|일수|금액|한도|조건|절차|주기|승인권자|예산)"
_COMPARE = re.compile(
    r"(이전|예전|과거|옛|직전|그\s*전|종전)\s*(의\s*)?([가-힣]{1,4}\s*)?(버전|규정|개정|기준|정책|지침|규칙)"
    r"|구버전|초안|개정|버전별|역대|변천|(변경|개정|버전)\s*이력|(버전|개정|규정)\s*(간\s*)?(차이|비교)"
    r"|" + _RULE_NOUN + r"\s*(이|가|은|는)?\s*(어떻게\s*|언제\s*)?"
    r"(바뀌었|바뀐|바뀌어\s*왔|바꼈|달라졌|달라진|달라지|변경(된|됐|되었|되어))"
    r"|(예전|과거|종전|옛날)\s*(과|와|이랑|보다|에\s*비해|대비)|이전\s*(과|와|보다|에\s*비해)\s*(비교|달라|바뀌|차이)"
    r"|(달라진|바뀐|변경된)\s*(점|부분|내용)"
    r"|변경\s*(사항|내용|내역|점)")
_ALL_HISTORY = re.compile(r"(모든|모두|전부|전체|역대|버전별|그동안|지금까지|이력|변천)")
_VERSION = re.compile(r"(?<![A-Za-z\d.])v(\d+\.\d+)(?!\.?\d)|(?<![\d.])(\d+\.\d+)\s*버전")
_OLDER = re.compile(
    r"전전\s*" + _VNOUN +
    r"|그보다\s*(더\s*)?(이전|전|예전|오래된|옛날)"
    r"|더\s*(이전|예전|오래된|옛날)\s*(의\s*)?" + _VNOUN +
    r"|더\s*(이전|예전|옛날)\s*(에|엔|것|거|꺼|은|는|으로|\?|$)" +
    r"|그\s*전\s*" + _VNOUN +
    r"|한\s*단계\s*(더\s*)?(이전|전|예전)"
    r"|(?<![A-Za-z\d.])v\d+\.\d+(?!\.?\d)\s*(보다\s*(더\s*)?(이전|전|예전|오래된)|의\s*(이전|직전|전)"
    r"|(이전|직전)\s*" + _VNOUN + r"?|전\s*" + _VNOUN + r"|전\s*(에|엔|까지|으로|의|\?|$))")
_TARGET = re.compile(r"\[대상 버전: ([^\]]+)\]")
DEEPER = re.compile(r"전전|더\s*(이전|예전|오래된|옛날)|한\s*단계\s*더")


# 형식 이름 앞에 와도 '특정 대상'을 뜻하지 않는 말(범위·문서 일반을 가리킴)
_SCOPE_WORDS = {"모든", "모두", "전체", "전부", "문서", "파일", "자료", "사내", "회사", "우리", "전체문서"}
_SCOPE_JOSA = re.compile(r"(에서|에|의|은|는|이|가|을|를|중|안|속|내)$")


def _subject_before(prefix: str) -> bool:
    """형식 이름 앞에 대상을 좁히는 말(예: '대한정밀', '인사팀')이 있는지.
    '대한정밀 이메일 목록'은 대한정밀의 이메일을 묻는 질의인데, 정규식 경로는 대상 없이 코퍼스 전체에서
    이메일을 모으므로 질문 경로로 보낸다. 한 글자 토막(예: '이메일'의 '이')은 무시한다."""
    for w in re.findall(r"[가-힣A-Za-z0-9]+", prefix):
        w = _SCOPE_JOSA.sub("", w)
        if len(w) >= 2 and w not in _SCOPE_WORDS:
            return True
    return False


def nl_pattern(q: str):
    if _INTERROGATIVE.search(q):
        return None
    for name in sorted(PATTERNS, key=len, reverse=True):
        i = q.find(name)
        rest = q[i + len(name):]
        if i >= 0 and (_AFTER_NAME.search(rest) or (_ALL_DOCS.search(q) and _EXTRACT.search(rest))):
            return None if _subject_before(q[:i]) else PATTERNS[name]
    return None


def regex_of(q: str):
    q = q.strip()
    if _REGEX_HINT.search(q):
        try:
            re.compile(q)
            return q
        except re.error:
            pass
    return nl_pattern(q)


def mentioned_versions(q: str, known=None) -> set:
    t = _TARGET.search(q)
    src = t.group(1) if t else q
    found = {"v" + (a or b) for a, b in _VERSION.findall(src)}
    return found if known is None else found & set(known)


def wants_older(q: str) -> bool:
    return bool(_OLDER.search(q)) and not _TARGET.search(q)


def history_scope(q: str, known=None) -> str:
    if _TARGET.search(q):
        return "explicit"
    if _OLDER.search(q):
        return "older"
    if mentioned_versions(q, known):
        return "explicit"
    if not _COMPARE.search(q):
        return "none"
    if _ALL_HISTORY.search(q):
        return "all"
    return "previous"


def rule_route(q: str) -> str:
    q = q.strip()
    if regex_of(q):
        return "regex"
    if _ASK.search(q):
        return "question"
    if len(q.split()) <= 3 or _CODE.search(q):
        return "keyword"
    return "question"


# ---------- LLM 라우터 ----------
LLM_PROMPT = """사내 문서 검색 질의를 분류하세요.
- regex: 정규식 패턴을 입력했거나, 특정 형식(전화번호·이메일·사업자번호 등)이 들어간 문서를 전부 찾는 목록형 요청
- keyword: 용어·이름·코드·문서명 같은 짧은 키워드 검색
- question: 자연어 질문이나 요청
JSON 출력: {"route": "regex" | "keyword" | "question"}
질의: """

ROUTE_SCHEMA = {"name": "route", "schema": {
    "type": "object", "additionalProperties": False, "required": ["route"],
    "properties": {"route": {"type": "string", "enum": list(ROUTES)}}}}


def llm_route(q: str, llm) -> str:
    try:
        r = llm.json([{"role": "user", "content": LLM_PROMPT + q}], schema=ROUTE_SCHEMA)["data"].get("route", "")
        if r == "regex" and not regex_of(q):
            r = "keyword"
        return r if r in ROUTES else rule_route(q)
    except Exception:
        return rule_route(q)


# ---------- 가중치 ----------
WEIGHTS = {
    "keyword": {"bm25": 1.0, "fuzzy": 0.6, "dense": 0.7},
    "question": {"bm25": 0.7, "dense": 1.0},
    "regex": {"regex": 1.0},
}
