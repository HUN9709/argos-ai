"""Jev choice adapter for replay experiments. The caller controls consent and call limits."""
from contextlib import closing
from http.client import HTTPSConnection
import json
import math
import re
import ssl
from time import monotonic_ns


MODEL = "jev-1.16.0"
_FIELDS = frozenset(("symbol", "ts", "price", "bid", "ask", "spread_bps", "obi", "ofi",
                     "microprice", "momentum_bps", "context_bps", "vwap", "strength", "held"))
_CHOICES = {
    "BUY": "Increase the simulated position if upside is likely to exceed the spread.",
    "SELL": "Reduce an existing simulated position if downside is likely.",
    "HOLD": "Leave the simulated position unchanged if uncertain or data is insufficient.",
}
_QUESTION = {
    "type": "choice",
    "instructions": (
        "Choose a near-term research signal from this one market snapshot. "
        "ts is UTC epoch milliseconds, bid and ask are best quotes, obi is order book "
        "imbalance, ofi is order flow imbalance and _bps values are basis points. "
        "held is the simulated share count. No short selling. Null means unavailable."
    ),
    "criteria": _CHOICES,
}
_MAX_BYTES = 16 * 1024
_ERROR = "Jev 연구 요청 또는 응답을 확인할 수 없습니다."


def _payload(key, frame):
    if (type(key) is not str or not re.fullmatch(r"[!-~]{1,512}", key)
            or type(frame) is not dict or frame.keys() != _FIELDS):
        raise ValueError
    state = frame.copy()
    if (type(state["symbol"]) is not str
            or not re.fullmatch(r"[0-9]{6}|[A-Z]{1,5}(?:[.-][A-Z])?", state["symbol"])
            or type(state["ts"]) is not int or not 0 < state["ts"] < 2**53
            or type(state["held"]) is not int or not 0 <= state["held"] <= 10_000):
        raise ValueError
    for name in _FIELDS - {"symbol", "ts", "held"}:
        value = state[name]
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
            raise ValueError
    body = json.dumps(dict(model=MODEL, state=state, questions={"action": _QUESTION}),
                      allow_nan=False, separators=(",", ":")).encode("ascii")
    if key.encode("ascii") in body:
        raise ValueError
    return body


def _unique(pairs):
    data = dict(pairs)
    if len(pairs) != len(data):
        raise ValueError
    return data


def _choice(raw):
    data = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    if (data.keys() != {"model", "answers", "usage"} or data["model"] != MODEL
            or data["answers"].keys() != {"action"}):
        raise ValueError
    usage = data["usage"]
    if (usage.keys() != {"input_tokens", "output_tokens"}
            or any(type(v) is not int or not 0 <= v <= 10**6 for v in usage.values())):
        raise ValueError
    answer = data["answers"]["action"]
    if (answer.keys() != {"type", "choice", "confidence", "probabilities"}
            or answer["type"] != "choice" or answer["choice"] not in _CHOICES):
        raise ValueError
    probabilities = answer["probabilities"]
    if (probabilities.keys() != _CHOICES.keys()
            or any(type(p) not in (int, float) or not 0 <= p <= 1
                   for p in [answer["confidence"], *probabilities.values()])
            or not math.isclose(sum(probabilities.values()), 1, abs_tol=1e-3)
            or probabilities[answer["choice"]] != max(probabilities.values())):
        raise ValueError
    return answer["choice"]


def predict(key, frame):
    """Perform a single fixed HTTPS POST, with no redirects, retries or error body logging."""
    try:
        start = monotonic_ns()
        payload = _payload(key, frame)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.load_default_certs()
        with closing(HTTPSConnection("api.typesafe.ai", context=context, timeout=8)) as conn:
            conn.set_debuglevel(0)
            conn.request("POST", "/v1/systemone", payload, {
                "Authorization": "Bearer " + key, "Content-Type": "application/json",
            })
            with conn.getresponse() as reply:
                if reply.status != 200 or reply.headers.get_content_type() != "application/json":
                    raise ValueError
                raw = reply.read(_MAX_BYTES + 1)
                if len(raw) > _MAX_BYTES:
                    raise ValueError
                action = _choice(raw)
        elapsed = (monotonic_ns() - start + 999_999) // 1_000_000
        return {"action": action, "latency_ms": elapsed}
    except Exception:
        pass
    # Drop nested transport and decoding exceptions, which could contain sensitive content.
    raise ValueError(_ERROR)
