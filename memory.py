"""Deterministic, read-only Korean chat fixtures. No keys, tools or remote sessions."""
from datetime import datetime, timedelta, timezone
import re


KST = timezone(timedelta(hours=9))
TOPICS = ("양자컴퓨터", "반도체", "로봇", "배터리", "인공지능")
DEFAULTS = dict(mode="auto", model="A", summary_model="A", threshold=75, target=40, recent=3,
                read=True, save=True, retain=True, handoff=False, daily=1000, monthly=10000)
# Input window, total window, reserved answer, prompt overhead in fixture tokens.
WINDOW = {"A": (12512, 12640, 128, 512), "B": (1408, 1408, 128, 256)}
_LIMITS = {"threshold": (2, 100), "target": (1, 99), "recent": (0, 20),
           "daily": (0, 1000000), "monthly": (0, 1000000)}
_UNTRUSTED = re.compile(
    r"뉴스|기사|친구|지인|인용|다른 사람|남이|라고|다고|[“”‘’'\"?]|아니|않|없|싫|관두|"
    r"취소|철회|해제|제거|지워|빼|말아|말자|금지|하지 마|거부|안\s*(돼|해|좋|보|하|할|바|원|가|넣|된|된다)")
_OPERATION = re.compile(r"실전|한도|주문|매수|매도|설정|계좌|거래|구독|권한|감시|송신|전송")
_SECRET = re.compile(r"비밀|인증|토큰|암호|키값|계좌\s*번호|비번|접근키|[가-힣]*키\s*[:=]")


def settings(*layers):
    """Merge global, module and conversation overrides in that order. No transport setting."""
    result = DEFAULTS.copy()
    for layer in layers:
        if type(layer) is not dict or layer.keys() - DEFAULTS.keys():
            raise ValueError("지원하지 않는 대화 설정입니다.")
        for k, value in layer.items():
            if (type(value) is not type(DEFAULTS[k])
                    or (k in _LIMITS and not _LIMITS[k][0] <= value <= _LIMITS[k][1])
                    or (k == "mode" and value not in ("off", "auto", "turn"))
                    or (k in ("model", "summary_model") and value not in WINDOW)):
                raise ValueError("대화 설정의 범위를 확인하세요.")
            result[k] = value
    if result["target"] >= result["threshold"]:
        raise ValueError("요약 목표 사용률은 시작 사용률보다 낮아야 합니다.")
    return result


def check_text(text):
    """Limit the offline demo to Hangul and punctuation. Never echo rejected inputs."""
    if (type(text) is not str or not text.strip() or len(text) > 2000
            or not re.fullmatch(r"[가-힣 .,?!“”‘’'\"·]+", text) or _SECRET.search(text)):
        raise ValueError("개인정보와 인증값을 제외한 한글과 문장 부호로 1~2000자 이내로 입력하세요.")
    return text.strip()


def candidate(text, now):
    """Only an explicit first-person statement can support an interest or a timed exclusion."""
    check_text(text)
    topics = [v for v in TOPICS if v in text]
    if len(topics) != 1 or _UNTRUSTED.search(text) or _OPERATION.search(text):
        return None
    topic, = topics
    compact = text.replace(" ", "").strip(".,!")
    if "제외" in compact:
        if "오늘" not in compact or not re.fullmatch(
                r"(오늘(만|장마감까지(만)?)?)?" + topic +
                r"(은|는|을|를)?(오늘(만|장마감까지(만)?)?)?제외(해|해줘|하자|해주세요)?", compact):
            return None
        expiry = datetime.fromtimestamp(now, KST)
        if "마감" in compact:
            expiry = expiry.replace(hour=15, minute=30, second=0, microsecond=0)
        else:
            expiry = (expiry + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        if expiry.timestamp() > now:
            return dict(topic=topic, kind="exclude", expires=expiry.isoformat())
    elif re.fullmatch(
            r"(나는|난|저는|제가|내)?(관심사에|관심주제에)?" + topic +
            r"(은|는|을|를|이|가|에도|에|도|에대해)?"
            r"(관심(이)?(있어|있어요|있다|있습니다|많아)|좋아해(요)?|"
            r"(관심(주제|종목|사|목록)(으로|에)?(추가|등록|저장|기억)?|기억|추가)"
            r"(해|해줘|해두자|하자|해주세요|야|예요)?)", compact):
        return dict(topic=topic, kind="interest", expires=None)
    return None


def _answer(text, now, memories):
    """The fixture has no access to the account or tools. A draft is never a command."""
    proposed = candidate(text, now)
    topics = [v for v in TOPICS if v in text]
    draft = None
    if _OPERATION.search(text):
        answer = "조회 전용 대화입니다. 주문과 운영 설정 변경은 처리하지 않습니다."
    elif proposed and proposed["kind"] == "exclude":
        answer = "오늘의 연구 제외 요청입니다. 거래 설정은 유지됩니다."
    elif (len(topics) == 1 and not _UNTRUSTED.search(text) and "제외" not in text
          and (proposed or re.search(r"보자|찾아|조사|분석|관련주|투자하자|살펴", text))):
        draft = dict(topic=topics[0], market="KRX", period="5분", status="draft")
        answer = "합성 종목 15개를 대상으로 조사 초안을 작성했습니다. 연구 시작은 별도로 선택하세요."
    elif "관심" in text and not topics:
        answer = f"활성 관심사는 {sum(m['kind'] == 'interest' for m in memories)}개입니다."
    else:
        answer = "한 번에 한 주제를 지정하세요. 예를 들어 ‘반도체에 관심 있어’라고 입력할 수 있습니다."
    return dict(text=answer, draft=draft, candidates=[proposed] if proposed else [])


def reply(text, now, memories, *, history):
    # Accept only the reconstructed conversation. Never pass session ids or auxiliary state.
    if any(p["role"] not in ("summary", "user", "assistant") for p in history):
        raise ValueError("대화 범위를 확인하세요.")
    return _answer(text, now, memories)


def validated_reply(value, text, now, memories):
    # Exact fixture contract rejects injected fields, quoted preferences and fabricated subjects.
    expected = _answer(text, now, memories)
    if value != expected:
        raise ValueError("응답 내용이나 기억 출처를 확인하지 못했습니다.")
    return expected


def tokens(text):
    """Synthetic meter. Each Unicode code point counts once, plus four tokens per record."""
    return len(text) + 4


def budget(model, mandatory=0):
    input_limit, total, answer, prompt = WINDOW[model]
    return min(input_limit, total - answer) - prompt - mandatory


def automatic(policy, used, limit):
    return policy["mode"] == "auto" and limit > 0 and used * 100 >= policy["threshold"] * limit


def _source(rows):
    return [[r["id"], r["version"]] for r in rows]


def _render(rows):
    """Derive a closed interval from evidence. No open-ended model text is persisted."""
    if (not rows or len(rows) % 2 or any(r["role"] != ("user", "assistant")[i % 2]
            or (i and r["id"] <= rows[i-1]["id"]) for i, r in enumerate(rows))):
        raise ValueError("완결된 대화 범위만 요약할 수 있습니다.")
    notes = []
    for r in rows[::2]:
        item = candidate(r["text"], r["at"])
        if item:
            note = item["topic"] + (" 관심" if not item["expires"] else " 제외 " + item["expires"] + "까지")
        elif r.get("draft"):
            note = r["draft"]["topic"] + " 조사 초안"
        elif _OPERATION.search(r["text"]):
            note = "운영 변경 불가"
        else:
            note = "미확정 질의"
        notes.append(f'#{r["id"]} {note}')
    return dict(start=rows[0]["id"], end=rows[-1]["id"], sources=_source(rows),
                text="사용자 요청 · " + " / ".join(notes))


def summarize(rows):
    return _render(rows)


def validated_summary(value, rows):
    expected = _render(rows)
    if value != expected:
        raise ValueError("요약 내용이나 출처를 확인하지 못했습니다.")
    return expected


def context(rows, summaries, policy, *, cutoff=float("inf"), sequence=None):
    """Construct chronological, exact coverage. A future summary cannot replace past evidence."""
    visible = [r for r in rows if r["at"] < cutoff or
               (r["at"] == cutoff and sequence is not None and r["seq"] <= sequence)]
    covered = max(0, len(visible) - 2 * policy["recent"])
    index = {}
    if policy["mode"] != "off":
        for s in summaries:
            if s["at"] < cutoff or (s["at"] == cutoff and sequence is not None and s["seq"] <= sequence):
                index[s["start"]] = s
    parts = []
    cursor = 0
    while cursor < len(visible):
        r = visible[cursor]
        s = index.get(r["id"])
        if s and s["sources"] and cursor + len(s["sources"]) <= covered:
            block = visible[cursor:cursor+len(s["sources"])]
            if _source(block) == s["sources"] and _render(block)["text"] == s["text"]:
                parts.append(dict(role="summary", text=s["text"], sources=s["sources"]))
                cursor += len(block)
                continue
        parts.append(dict(role=r["role"], text=r["text"], sources=_source([r])))
        cursor += 1
    return parts


def chunks(rows, policy, parts, limit, *, manual=False):
    """Choose whole turns only. Reuse validated summaries and preserve the recent raw tail."""
    measured = sum(tokens(p["text"]) for p in parts)
    if not manual and not automatic(policy, measured, limit):
        return []
    stop = len(rows) if manual else len(rows) - 2 * policy["recent"]
    known = {pair[0] for p in parts if p["role"] == "summary" for pair in p["sources"]}
    target = limit * policy["target"] // 100
    capacity = budget(policy["summary_model"])
    groups, current, size = [], [], 0
    for i in range(0, stop, 2):
        turn = rows[i:i+2]
        if len(turn) < 2:
            break
        weight = sum(tokens(r["text"]) for r in turn)
        if (turn[0]["id"] in known or weight + size > capacity
                or (current and tokens(_render(current+turn)["text"]) > 128)):
            if current:
                groups.append(current)
                current, size = [], 0
            if turn[0]["id"] in known:
                continue
        if weight > capacity:
            raise ValueError("요약 모델의 입력 한도를 초과했습니다.")
        current.extend(turn)
        size += weight
        measured -= weight - tokens(_render(turn)["text"])
        if not manual and measured <= target:
            break
    if current:
        groups.append(current)
    return groups
