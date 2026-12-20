"""Seeded offline tabular Q-learning for paper proposals and an independent risk veto.

No orders, remote calls or mutable account handles cross this module's boundary.
Training and Studio replay share a simulator. The legacy experiment uses its own ledger.
"""
from datetime import datetime, timedelta
import hashlib
import json
import math
import random
import re


VERSION = "argos.q5m.v1"
PERIOD = timedelta(minutes=5)
REGULAR = "argos.regular_tape.v1"
INITIAL_CASH = 10_000_000
CAP, LIMIT = 10, 1000
ALPHA, GAMMA = .25, .90
Q_SCALE = 1_000_000  # fixed micro-bp in exported tables, including exact zero
ACTIONS = {"trade": ("keep", "enter", "exit"), "risk": ("veto", "half", "pass")}


def _integer(value, minimum=0):
    return type(value) is int and minimum <= value <= 2**53-1


def _instant(value):
    if not isinstance(value, str) or not re.fullmatch(
            r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?\+09:00", value):
        raise ValueError("한국 표준시를 사용하세요.")
    return datetime.fromisoformat(value)


def _period(frame):
    if frame.get("data_version") != REGULAR:
        return PERIOD
    size = frame.get("interval_minutes")
    if type(size) is not int or size not in (1, 5, 15, 30):
        raise ValueError("지원하지 않는 정규장 판단 간격입니다.")
    return timedelta(minutes=size)


def _checked_window(rows, code, end, step, cutoff, cutoff_seq):
    if not isinstance(rows, list) or len(rows) < 3:
        raise ValueError
    window = rows[-3:]
    for i, bar in enumerate(window):
        when = end - step * (2-i)
        available = _instant(bar["available"])
        seq = bar.get("ingest_seq")
        if (bar.get("confirmed") is not True or bar.get("kind") != "bar"
                or bar.get("market") != "KRX" or bar.get("symbol") != code
                or bar.get("day") != end.date().isoformat() or when.date() != end.date()
                or _instant(bar["occurred"]) != when
                or not when <= _instant(bar["collected"]) <= available <= cutoff
                or ("ingest_seq" in bar and not _integer(seq))
                or (available == cutoff and cutoff_seq is not None
                    and (not _integer(seq) or seq > cutoff_seq))
                or not _integer(bar["close"], 1) or not _integer(bar["volume"])):
            raise ValueError
    return window


def _observe(view):
    """Retain only point-in-time features, never an ID, future price or selector score."""
    try:
        code, end = view["symbol"], _instant(view["at"])
        cutoff = _instant(view.get("input_cutoff", view["at"]))
        seq = view.get("cutoff_seq")
        period = _period(view)
        rolling = view.get("data_version") == REGULAR and view["interval_minutes"] == 1
        if (not re.fullmatch(r"[0-9]{6}", code) or (not rolling and end.minute % 5) or end.second or end.microsecond
                or not end <= cutoff < end + period or (seq is not None and not _integer(seq))
                or view["ready"] is not True):
            return None
        bars = _checked_window(view["bars"], code, end, PERIOD, cutoff, seq)
        minutes = _checked_window(view["minutes"], code, end, timedelta(minutes=1), cutoff, seq)
        price, last = bars[-1]["close"], bars[-2]["close"]
        if minutes[-1]["close"] != price:
            return None
        volume_up = bars[-1]["volume"] > bars[-2]["volume"]
        # Two time scales and a short volume expansion indicator, all dimensionless.
        features = (price > bars[0]["close"], minutes[-1]["close"] > minutes[0]["close"],
                    volume_up, price * 100 <= last * 98)
        return price, features, price > last and volume_up
    except (TypeError, ValueError, KeyError, AttributeError, OverflowError):
        return None


def _account_ok(account, symbol):
    try:
        held = account["positions"].get(symbol, 0)
        return (_integer(held) and held <= CAP and _integer(account["equity"], 1)
                and _integer(account["peak"], account["equity"])
                and all(_integer(account[k]) for k in ("cash", "available", "reserved"))
                and account["available"] + account["reserved"] == account["cash"]
                and isinstance(account["open_orders"], list)
                and not any(o["symbol"] == symbol or o["status"] == "UNKNOWN"
                            for o in account["open_orders"]))
    except (TypeError, AttributeError, KeyError):
        return False


def _state(obs, account, held, entry):
    _, indicators, _ = obs
    bits = indicators + (bool(held), entry, account["available"] * 4 < account["equity"],
                         account["reserved"] > 0, account["equity"] * 100 < account["peak"] * 99)
    return "".join("1" if bit else "0" for bit in bits)


def _fixed(obs, held, candidate):
    """Mirror the rule strategy during risk-only training."""
    if held and obs[1][-1]:
        return "exit"
    return "enter" if candidate and obs[2] else "keep"


def _quantity(account, price, held, target, fee):
    qty = max(0, min(CAP, account["equity"] * target // (10000 * price)) - held)
    return _affordable(qty, account["available"], price, fee)


def _affordable(qty, cash, price, fee):
    while qty and qty * price + qty * price * fee // 10000 > cash:
        qty -= 1
    return qty


def _options(kind, obs, account, code, candidate, fee):
    held = account["positions"].get(code, 0)
    can_add = candidate and _quantity(account, obs[0], held, LIMIT, fee)
    # The risk model only sees an entry flag if the original policy proposes it.
    entry = bool(can_add) and (kind == "trade" or _fixed(obs, held, candidate) == "enter")
    key = _state(obs, account, held, entry)
    if kind == "trade":
        actions = ("keep",) + (("enter",) if can_add else ()) + (("exit",) if held else ())
    else:
        # The gate can only affect an actual increase proposed by the fixed strategy.
        actions = ACTIONS["risk"] if entry else ("pass",)
    return key, actions


def _digest(model):
    body = {k:v for k,v in model.items() if k != "digest"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def validate(model, kind=None):
    """Validate a JSON checkpoint. The checksum detects accidental changes, not authorship."""
    if (not isinstance(model, dict)
            or set(model) != {"version", "kind", "seed", "fee_bps", "tax_bps", "q", "digest"}
            or model["version"] != VERSION or model["kind"] not in ("trade", "risk")
            or (kind is not None and model["kind"] != kind)
            or not all(_integer(model[k]) for k in ("seed", "fee_bps", "tax_bps"))
            or model["fee_bps"] + model["tax_bps"] > 10000
            or not isinstance(model["q"], dict) or not 0 < len(model["q"]) <= 512):
        raise ValueError("학습 모델 규격 오류")
    for key, row in model["q"].items():
        if (not isinstance(key, str) or not re.fullmatch("[01]{9}", key) or not isinstance(row, dict)
                or set(row) != set(ACTIONS[model["kind"]])
                or any(type(v) is not int or abs(v) >= 2**53 for v in row.values())):
            raise ValueError("학습 상태 또는 행동 값 오류")
    if model["digest"] != _digest(model):
        raise ValueError("학습 모델 검증값 불일치")
    return True


def _result(intent, target, reason):
    return dict(intent=intent, target_bps=target, reason=reason)


def state_known(model, view, account, candidate, proposal):
    """Coverage of eligible inferences, excluding invalid or unaffordable risk requests."""
    validate(model)
    obs = _observe(view)
    if obs is None or type(candidate) is not bool or not _account_ok(account, view["symbol"]):
        return None
    if model["kind"] == "trade":
        key, _ = _options("trade", obs, account, view["symbol"], candidate, model["fee_bps"])
    else:
        held = account["positions"].get(view["symbol"], 0)
        target = proposal.get("target_bps")
        if (proposal.get("intent") != "target" or not _integer(target, 1) or target > LIMIT
                or not _quantity(account, obs[0], held, target, model["fee_bps"])):
            return None
        key = _state(obs, account, held, True)
    return key in model["q"]


def propose(model, view, account, candidate):
    """Read-only greedy inference with no exploration of unavailable actions."""
    validate(model, "trade")
    obs = _observe(view)
    if obs is None or type(candidate) is not bool or not _account_ok(account, view["symbol"]):
        return _result("missing", None, "확정 봉·계좌·미체결 상태 확인 필요")
    key, choices = _options("trade", obs, account, view["symbol"], candidate, model["fee_bps"])
    values = model["q"].get(key)
    if values is None:
        return _result("keep", None, "학습하지 않은 상태 · 유지")
    action = max(choices, key=values.get)
    if action == "exit":
        return _result("target", 0, "공유 Q 정책 · 보유분 매도 제안")
    if action == "enter":
        return _result("target", LIMIT, "공유 Q 정책 · 목표 비중 10%")
    return _result("keep", None, "공유 Q 정책 · 유지")


def reduce_risk(risk_model, view, account, proposal):
    """Filter positive targets only. A veto cannot create a sell or reverse a hold."""
    validate(risk_model, "risk")
    intent = proposal.get("intent") if isinstance(proposal, dict) else None
    target = proposal.get("target_bps") if isinstance(proposal, dict) else None
    if intent in ("missing", "keep") and target is None:
        return _result(intent, None, proposal.get("reason", "원래 판단 유지"))
    if intent != "target" or not _integer(target) or target > LIMIT:
        return _result("missing", None, "목표 비중 형식 또는 한도 오류")
    obs = _observe(view)
    if obs is None or not _account_ok(account, view["symbol"]):
        return _result("missing", None, "위험 판단용 시세 또는 계좌 확인 필요")
    if target == 0:
        return _result("target", 0, proposal.get("reason", "보유분 감축 심사"))
    held = account["positions"].get(view["symbol"], 0)
    values = risk_model["q"].get(_state(obs, account, held, True))
    if values is None or not _quantity(account, obs[0], held, target, risk_model["fee_bps"]):
        return _result("keep", None, "학습하지 않은 상태 또는 추가 매수 여력 없음")
    action = max(ACTIONS["risk"], key=values.get)
    if action == "veto":
        return _result("keep", None, "위험 Q 정책 · 증액 보류")
    if action == "half":
        if not _quantity(account, obs[0], held, target//2, risk_model["fee_bps"]):
            return _result("keep", None, "위험 Q 정책 · 축소 후 신규 수량 없음")
        return _result("target", target//2, "위험 Q 정책 · 제안 비중 절반으로 축소")
    return _result("target", target, "위험 Q 정책 · 원래 제안 심사")


def _frame(frame):
    """Validate and compress a training frame before repeating any episodes."""
    start = _instant(frame["at"])
    cutoff = _instant(frame.get("input_cutoff", frame["at"]))
    decision = _instant(frame.get("decision_at", frame["at"]))
    order_at = _instant(frame.get("order_at", frame["at"]))
    if not start <= cutoff <= decision <= order_at < start + _period(frame):
        raise ValueError("입력 마감과 판단·주문 가능 시각 순서를 확인하세요.")
    views = frame["views"]
    # Old callers supply a complete panel. New callers declare required feeds
    # before the session and may omit individual optional observations.
    required = set(frame.get("required", views))
    if not required.issubset(views):
        raise ValueError("모집단 밖의 필수 관찰 종목입니다.")
    obs = {}
    for code in sorted(views):
        view = views[code]
        if frame.get("data_version") == REGULAR and (
                view.get("data_version") != REGULAR or _period(view) != _period(frame)):
            raise ValueError("정규장 판단 주기가 다릅니다.")
        if (view["symbol"] != code or view["at"] != frame["at"]
                or _instant(view.get("input_cutoff", view["at"])) != cutoff
                or view.get("cutoff_seq") != frame.get("cutoff_seq")):
            return None
        if view.get("ready") is False and code not in required:
            continue
        value = _observe(view)
        if not value:
            return None
        obs[code] = value
    if not obs:
        return None
    if frame.get("data_version") == REGULAR:
        # A regular tape is settled by the caller's research ledger. Never
        # compress a sequence of minute slices to a single first print.
        return start, obs, set(frame["candidates"]), None
    first = {}
    for tick in frame["ticks"]:
        try:
            code = tick["symbol"]
            occurred, collected, available = (_instant(tick[k]) for k in ("occurred","collected","available"))
            if (code not in obs or tick["kind"] != "tick" or tick["source"] != "stream"
                    or tick["market"] != "KRX" or tick["day"] != frame["at"][:10]
                    or not order_at < occurred <= collected <= available < start + PERIOD
                    or not _integer(tick["price"], 1) or not _integer(tick["volume"], 1)
                    or ("ingest_seq" in tick and not _integer(tick["ingest_seq"]))
                    or not _integer(tick["seq"], 1) or not isinstance(tick["id"], str) or not tick["id"]):
                continue
            key = (available, tick.get("ingest_seq", -1), occurred, tick["seq"], tick["id"])
            if code not in first or key < first[code][0]:
                first[code] = key, tick["price"], tick["volume"]
        except (TypeError, KeyError, ValueError):
            continue
    tape = sorted((key, s, price, volume) for s,(key,price,volume) in first.items())
    return start, obs, set(frame["candidates"]), tape


def _episodes(sessions, regular=False):
    segments, skipped = [], 0
    previous = None
    interval = None
    for day in sessions:
        segment = []
        universe = None
        for i, frame in enumerate(day):
            period = _period(frame)
            if regular != (frame.get("data_version") == REGULAR) or interval not in (None, period):
                raise ValueError("학습 자료의 주기와 체결 방식이 일치해야 합니다.")
            interval = period
            when = _instant(frame["at"])
            if previous is not None and when <= previous:
                raise ValueError("훈련 시점은 중복 없이 시간순이어야 합니다.")
            compressed = _frame(frame)
            if i and (not compressed or not segment or when - previous != period
                      or when.date() != previous.date() or frame["views"].keys() != universe):
                skipped += 1
                if len(segment) > 1:
                    segments.append(segment)
                segment = []
            # Only the terminal auction mark values positions. Intermediate
            # carry marks must not produce policy updates or actions.
            if compressed and not (regular and frame.get("auction") and i+1 < len(day)):
                segment.append(compressed)
            universe = frame["views"].keys()
            previous = when
        if len(segment) > 1:
            segments.append(segment)
    if not segments:
        raise ValueError("이어지는 유효 훈련 시점이 없습니다.")
    return segments, skipped


def _move(current, following, account, targets, fee, tax, slip=0, receipts=None):
    """Allocate on current closes, then consume the first eligible print in arrival order."""
    _, obs, _, tape = current
    positions = account["positions"].copy()
    cash = free = account["cash"]
    plans = {}
    for code, target in targets.items():
        if target is None:
            continue
        held, price = positions.get(code, 0), obs[code][0]
        qty = _quantity(account, price, held, target, fee) if target else held
        if target:
            qty = _affordable(qty, free, price, fee)
            free -= qty*price + qty*price*fee//10000
        plans[code] = (qty, bool(target))
    flows = {}
    for stamp, code, reference, volume in tape:
        if code not in plans:
            continue
        qty, buy = plans[code]
        # Apply adverse slippage once, before the affordability check and costs.
        adjustment = (reference * slip + 9999) // 10000
        price = reference + adjustment if buy else max(1, reference - adjustment)
        qty = min(qty, volume)
        if buy:
            qty = _affordable(qty, cash, price, fee)
        if qty <= 0:
            continue
        gross = qty * price
        flow = (-gross if buy else gross - gross*tax//10000) - gross*fee//10000
        flows[code] = flow
        cash += flow
        positions[code] = positions.get(code, 0) + (qty if buy else -qty)
        if receipts is not None:
            receipts.append(dict(symbol=code, status="filled", side="buy" if buy else "sell",
                                 qty=qty, price=price, reference=reference, slippage=abs(reference-price)*qty,
                                 fee=gross*fee//10000, tax=0 if buy else gross*tax//10000,
                                 occurred=stamp[2].isoformat(), available=stamp[0].isoformat()))
    gains = {}
    exposed = {s for s in positions if positions[s] or account["positions"].get(s, 0)}
    missing = exposed - following[1].keys()
    if missing:
        # We can know a fill without knowing its next valuation. Record that
        # exposure but never compute a reward or reuse an old closing price.
        return dict(missing=missing), None, len(flows)
    for code, value in obs.items():
        if code not in following[1]:
            continue
        gains[code] = (flows.get(code, 0) + positions.get(code, 0)*following[1][code][0]
                       - account["positions"].get(code, 0)*value[0])
    equity = account["equity"] + sum(gains.values())
    return dict(cash=cash, available=cash, equity=equity, peak=max(account["peak"], equity),
                reserved=0, positions=positions), gains, len(flows)


def _fit(segments, kind, seed, epochs, fee, tax, slip=0, settle=None):
    rng = random.Random(seed if kind == "trade" else seed ^ 0x4152474F53)
    q = {}
    transitions = fills = 0
    for epoch in range(epochs):
        epsilon = .6 - .5 * epoch / max(1, epochs-1)
        account = None
        for index, segment in enumerate(segments):
            if settle is None:
                account = None
            awaiting = set()
            for i, (frame, future) in enumerate(zip(segment, segment[1:])):
                _, obs, candidates, _ = frame
                if account is None:
                    if not awaiting.issubset(obs):
                        continue
                    account = dict(cash=INITIAL_CASH, available=INITIAL_CASH, equity=INITIAL_CASH,
                                   peak=INITIAL_CASH, reserved=0, positions={})
                picks, targets = {}, {}
                for code, value in obs.items():
                    candidate = code in candidates
                    key, choices = _options(kind, value, account, code, candidate, fee)
                    values = q.setdefault(key, dict.fromkeys(ACTIONS[kind], 0.))
                    action = rng.choice(choices) if rng.random() < epsilon else max(choices, key=values.get)
                    picks[code] = key, action
                    trade = action if kind == "trade" else _fixed(
                        value, account["positions"].get(code, 0), candidate)
                    if trade == "enter" and action != "veto":
                        targets[code] = LIMIT//2 if action == "half" else LIMIT
                    elif trade == "exit":
                        targets[code] = 0
                if settle is None:
                    nxt, gains, matched = _move(frame, future, account, targets, fee, tax, slip)
                else:
                    nxt, gains, matched = settle(frame, future, account, targets)
                fills += matched
                if gains is None:
                    # End the simulated segment and wait until the missing feeds
                    # return. The prior account must not provide a bootstrap value.
                    awaiting = nxt["missing"]
                    account = None
                    continue
                bootstrap = i + 2 < len(segment)
                if settle is not None and not bootstrap and index+1 < len(segments):
                    # There is no order at the closing mark. Only positions that
                    # survived the final execution window earn the overnight gap,
                    # including unsold residue after a liquidation attempt.
                    opening = segments[index+1][0]
                    if opening[0].date() <= future[0].date() or future[1].keys() != opening[1].keys():
                        raise ValueError("정규장 학습 거래일과 종목 구성을 확인하세요.")
                    for code, qty in nxt["positions"].items():
                        gap = qty*(opening[1][code][0] - future[1][code][0])
                        gains[code] += gap
                        nxt["equity"] += gap
                    nxt["peak"] = max(nxt["peak"], nxt["equity"])
                    future, bootstrap = opening, True
                updates = {}
                # A simultaneous batch shares one pre-update value function. Pool rewards
                # of identical state/action pairs before touching the shared table.
                drawdown = account["equity"]/account["peak"] - nxt["equity"]/nxt["peak"]
                account_reward = sum(gains.values()) * 10000 / account["equity"] - 10000 * max(0, drawdown)
                for code, (key, action) in picks.items():
                    if code not in gains:
                        continue
                    reward = gains[code] * 10000 / account["equity"]
                    if kind == "risk":
                        reward = account_reward
                    if bootstrap:
                        next_key, choices = _options(kind, future[1][code], nxt, code,
                                                    code in future[2], fee)
                        if next_key in q:
                            reward += GAMMA * max(q[next_key][a] for a in choices)
                    updates.setdefault((key, action), []).append(reward)
                    transitions += 1
                for (key, action), values in updates.items():
                    q[key][action] += ALPHA * (math.fsum(values)/len(values) - q[key][action])
                account = nxt
    if not transitions:
        raise ValueError("보상을 계산할 수 있는 연속 훈련 관찰이 없습니다.")
    fixed = {key: {a: round(v * Q_SCALE) for a, v in row.items()} for key, row in q.items()}
    model = dict(version=VERSION, kind=kind, seed=seed, fee_bps=fee, tax_bps=tax, q=fixed)
    model["digest"] = _digest(model)
    validate(model)
    return model, transitions, fills


def train(sessions, seed, *, epochs=12, fee_bps=10, tax_bps=20, slippage_bps=0, settle=None):
    """Fit only the supplied training sessions and return portable JSON checkpoints."""
    if (not _integer(seed) or not _integer(epochs, 1) or not _integer(fee_bps)
            or not _integer(tax_bps) or fee_bps+tax_bps > 10000
            or not _integer(slippage_bps) or slippage_bps > 1000):
        raise ValueError("훈련 설정 오류")
    if settle is not None and not callable(settle):
        raise ValueError("정규장 연구 원장을 확인하세요.")
    segments, skipped = _episodes(sessions, regular=settle is not None)
    if settle is not None and skipped:
        raise ValueError("정규장 학습에는 연속된 관측 자료가 필요합니다.")
    trade, transitions, fills = _fit(segments, "trade", seed, epochs, fee_bps, tax_bps, slippage_bps, settle)
    risk, risk_transitions, risk_fills = _fit(segments, "risk", seed, epochs, fee_bps, tax_bps, slippage_bps, settle)
    stats = dict(epochs=epochs, transitions=transitions, risk_transitions=risk_transitions,
                 skipped=skipped, states=len(trade["q"]), risk_states=len(risk["q"]),
                 usable_pairs=sum(len(day)-1 for day in segments), segments=len(segments),
                 fills=fills, risk_fills=risk_fills)
    return dict(model=trade, risk_model=risk, stats=stats)


def replay_step(current, following, account, targets, *, fee_bps, tax_bps, slippage_bps):
    """Same cash, participation cap and execution logic as training, plus paper receipts."""
    if (not _integer(fee_bps) or not _integer(tax_bps) or fee_bps + tax_bps > 10000
            or not _integer(slippage_bps) or slippage_bps > 1000):
        raise ValueError("거래비용 설정 오류")
    first, last = _frame(current), _frame(following)
    if (not first or not last or first[3] is None or last[3] is None
            or first[0].date() != last[0].date() or last[0] - first[0] != PERIOD
            or first[1].keys() != last[1].keys() or not set(targets) <= first[1].keys()
            or not set(account["positions"]) <= first[1].keys()
            or not all(_integer(v) and v <= LIMIT for v in targets.values())
            or not all(_account_ok(account, symbol) for symbol in first[1])
            or account["reserved"] or account["open_orders"]
            or account["equity"] != account["cash"] + sum(first[1][code][0] * qty
                                                          for code, qty in account["positions"].items())):
        raise ValueError("재생 구간과 계좌 상태를 확인하세요.")
    receipts = []
    updated, gains, _ = _move(first, last, account, targets, fee_bps, tax_bps, slippage_bps, receipts)
    updated["open_orders"] = []
    return updated, gains, receipts


def _example():
    """Short synthetic teaching tape for the independent command, not an evaluation."""
    start = _instant("2026-12-07T10:00:00+09:00")
    frames = []
    for i in range(12):
        at = start + i*PERIOD
        views, ticks = {}, []
        for symbol, unit in (("005930", 100), ("000660", 200)):
            def bar(j, interval):
                stamp = (at - timedelta(minutes=j*interval)).isoformat()
                close = unit * (900 + i*5 - j*interval)
                return dict(symbol=symbol, kind="bar", day=stamp[:10], market="KRX", confirmed=True,
                            occurred=stamp, collected=stamp, available=stamp,
                            close=close, volume=(200+i*5 - j*interval)*interval)
            views[symbol] = dict(symbol=symbol, at=at.isoformat(), ready=True,
                                 bars=[bar(j, 5) for j in (2,1,0)], minutes=[bar(j, 1) for j in (2,1,0)])
            stamp = (at + timedelta(seconds=1)).isoformat()
            ticks.append(dict(id=f"{symbol}-{i}", seq=i+1, kind="tick", symbol=symbol,
                              day=stamp[:10], market="KRX", source="stream",
                              occurred=stamp, collected=stamp, available=stamp, volume=20,
                              price=views[symbol]["bars"][-1]["close"] + unit))
        frames.append(dict(at=at.isoformat(), views=views, candidates=list(views), ticks=ticks))
    return frames


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    tape = _example()
    fit = train([tape], 7)
    fresh = dict(positions={}, open_orders=[], cash=INITIAL_CASH, available=INITIAL_CASH,
                 peak=INITIAL_CASH, equity=INITIAL_CASH, reserved=0)
    first = tape[0]["views"]["005930"]
    print(json.dumps(dict(stats=fit["stats"], digest=fit["model"]["digest"],
                          proposal=propose(fit["model"], first, fresh, True)),
                     ensure_ascii=False, allow_nan=False))
