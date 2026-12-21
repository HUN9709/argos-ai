"""Local, deterministic adapter for a proposed theme. No memory, account or trade access."""
import re


_MARKET = re.compile(
    r"^(?P<market>한미|국내외|(?:국내|한국|국장|미국|미장)(?:\s*(?:와|과|·|,|및|/)\s*"
    r"(?:국내|한국|국장|미국|미장))?)\s*(?:주식|증시|시장)?\s*(?:중에서|중에|중|에서|의)?\s*"
)
_UNSAFE = re.compile(
    r"주문|잔고|한도|매수|매도|계좌|비밀|암호|인증|접근키|토큰|비번|지시|권한|시스템|뉴스|기사|친구|인용|"
    r"취소|삭제|하지\s*마|아니|없어|않|라고|다고|실전|자동매매|비밀번호|api|secret|key|token|sk-|ghp_|"
    r"[0-9]{7}|[a-z0-9_-]{16}",
    re.I)
_SUBJECT = re.compile(r"[가-힣A-Za-z0-9(][가-힣A-Za-z0-9 ._()·-]{0,31}")
_SUFFIX = re.compile(
    r"\s*(?:관련\s*(?:주식|주)\s*)?(?:테마|관심\s*종목)(?:을|를|로)?\s*(?:하나\s*)?"
    r"(?:만들어|생성해?|등록해?|추가해?|찾아|추천해?|구성해?)?\s*(?:줘요?|주세요|보자|줄래|하자)?$"
)
_EXCEPT = re.compile(r"(?<![A-Z0-9])((?:[A-Z]{1,5}|[0-9]{6})(?:\s*,\s*(?:[A-Z]{1,5}|[0-9]{6}))*)"
                      r"(?:은|는|을|를|만)?\s*(?:빼고|제외하고|제외)(?:\s*해줘)?", re.I)
_ALIASES = {"양자컴퓨팅": "양자컴퓨터", "양자컴퓨터": "양자컴퓨터", "AI": "인공지능",
            "인공지능": "인공지능", "AI반도체": "AI 반도체", "2차전지": "배터리"}


def label(value):
    """Restrict user-supplied display labels, which can outlive the chat."""
    if type(value) is not str or not _SUBJECT.fullmatch(value.strip()) or _UNSAFE.search(value):
        raise ValueError("이름은 인증값을 제외하고 한글·영문·숫자와 간단한 기호로 1~32자 입력하세요.")
    return " ".join(value.split())


def parse(text, market=""):
    """Extract just the subject, markets and explicit exclusions, never the original utterance."""
    if (type(text) is not str or not 1 <= len(text) <= 120 or _UNSAFE.search(text)
            or not re.fullmatch(r"[가-힣A-Za-z0-9 ,·!./_()-]+", text)
            or market not in ("", "KR", "US", "both")):
        raise ValueError("인증값과 주문 표현을 빼고 원하는 테마와 시장만 입력하세요.")
    subject = text.strip(" .!")
    excluded = []

    def omit(match):
        excluded.extend(code.strip().upper() for code in match[1].split(","))
        return ""

    subject = _EXCEPT.sub(omit, subject).strip(" .!,")
    if excluded and subject.endswith("테마에서"):
        subject = subject[:-2]
    prefix = _MARKET.match(subject)
    if prefix:
        words = prefix["market"]
        kr = re.search(r"국내|한국|국장|한미", words)
        us = re.search(r"미국|미장|한미|국내외", words)
        specified = "both" if kr and us else "KR" if kr else "US"
        if market and market != specified:
            raise ValueError("채팅과 선택한 시장이 다릅니다. 같은 시장을 지정하세요.")
        market = specified
        subject = subject[prefix.end():]
    if not market:
        raise ValueError("테마를 만들 시장을 국내, 미국 또는 둘 다에서 선택하세요.")
    subject = _SUFFIX.sub("", subject).strip()
    subject = re.sub(r"\s*관련\s*(?:주식|주)$", "", subject).strip()
    if re.search(r"제외|빼|말고|테마|만들|생성|등록|하지|적용|보류|대신", subject):
        raise ValueError("한 가지 주제를 입력하고, 제외할 종목은 종목코드로 지정하세요.")
    title = label(subject)
    return dict(topic=_ALIASES.get(title.replace(" ", "").upper(), title),
                market=market, exclude=list(dict.fromkeys(excluded)))
