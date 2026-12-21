"""4.6-M. Isolated Korean intraday research ledger shared by every comparator."""
from dataclasses import dataclass
from datetime import datetime, timedelta
import math
import re
from statistics import mean

FEATURES = ("ret1", "ret3", "intrabar", "range", "day_return", "volume_change",
            "volume_log", "clock", "forecast")
CASH, LONG = 0, 1
KST = timedelta(hours=9)


def valid_width(value):
    return type(value) is int and value in (32, 128, 256)


def _check(ok):
    if not ok:
        raise ValueError("완성 봉의 종목·날짜·간격·가격·거래량과 예측값을 확인하세요.")


def _integer(x, low, high):
    return type(x) is int and low <= x <= high


def _clip(n):
    return max(-5., min(5., n))


def observation(prefix, forecast=0.):
    """Only current and previous confirmed bars. Returns are scaled to percentage points."""
    last = prefix[-1]
    close = last["close"]
    before = prefix[-2] if len(prefix)>1 else last
    third = prefix[-4] if len(prefix)>=4 else prefix[0]
    stamp = datetime.fromisoformat(last["ts"])
    return (_clip(100*(close/before["close"]-1)),
            _clip(100*(close/third["close"]-1)),
            _clip(100*(close/last["open"]-1)),
            _clip(100*(last["high"]-last["low"])/last["open"]),
            _clip(100*(close/prefix[0]["open"]-1)),
            _clip(math.log((1+last["volume"])/(1+before["volume"]))),
            math.log1p(last["volume"])/20,
            (stamp.hour*60+stamp.minute-540)/390, _clip(100*forecast))


@dataclass(frozen=True)
class Episode:
    date: str
    bars: tuple
    features: tuple


def prepare(payload, forecasts):
    symbol, days, cfg = payload["symbol"], payload["days"], payload["config"]
    _check(type(symbol) is str and re.fullmatch("[0-9]{6}",symbol) and symbol == cfg["symbol"])
    _check(type(days) is list and 2 <= len(days) <= 5000
           and _integer(payload["train_days"],1,len(days)-1))
    _check(_integer(cfg["interval"],1,15) and cfg["interval"] in (1,5,15)
           and valid_width(cfg.get("width",32))
           and _integer(cfg["capital"],100_000,10**9)
           and _integer(cfg["cost_bps"],0,500) and _integer(cfg["slip_bps"],0,200)
           and _integer(cfg["epochs"],1,100) and _integer(cfg["seed"],1,999999)
           and cfg["model"] in ("both","ppo","recurrent") and cfg["device"] in ("cpu","cuda")
           and cfg["kronos"] in ("off","small","base"))
    _check((cfg["kronos"] == "off") == (forecasts is None))
    _check(forecasts is None or (type(forecasts) is list and len(forecasts)==len(days)))
    episodes = []
    date = ""
    for i, day in enumerate(days):
        _check(type(day["date"]) is str and day["date"] > date)
        date = day["date"]
        rows = day["bars"]
        _check(type(rows) is list and 3 <= len(rows) <= 390)
        preds = forecasts[i] if forecasts is not None else [0.]*len(rows)
        _check(type(preds) is list and len(preds)==len(rows))
        last = None
        features = []
        for j, row in enumerate(rows):
            _check(type(row) is dict and type(row["ts"]) is str)
            when = datetime.fromisoformat(row["ts"])
            _check(when.utcoffset()==KST and when.date().isoformat()==date
                   and when.second == when.microsecond == 0
                   and (last is None or when-last==timedelta(minutes=cfg["interval"])))
            last = when
            _check(all(_integer(row[k],1,10**10) for k in ("open","high","low","close"))
                   and row["low"] <= min(row["open"],row["close"])
                   and row["high"] >= max(row["open"],row["close"])
                   and _integer(row["volume"],0,10**12))
            _check(type(preds[j]) in (int,float) and math.isfinite(preds[j]))
            if j+1<len(rows):
                features.append(observation(rows[:j+1],preds[j]))
        episodes.append(Episode(date,tuple(rows),tuple(features)))
    return episodes


class Ledger:
    """Long/cash targets. Flat at each open, close at estimated net liquidation value."""

    def __init__(self, config):
        self.capital = config["capital"]
        self.cost = config["cost_bps"]
        self.slip = config["slip_bps"]

    def charges(self, gross):
        # Half the round-trip cost per leg plus one-way slippage. Round each to nearest won.
        return (gross*self.cost+10000)//20000 + (gross*self.slip+5000)//10000

    def settle(self, episode, choose):
        cash = peak = previous = self.capital
        held = fees = turnover = fills = unfilled = exposure = 0
        dd = 0.
        rewards = []
        for t, row in enumerate(episode.bars[1:]):
            target = choose(t,int(held>0))
            if target != int(held>0):
                # Decision size uses only the observed close. A gap or low volume can shrink a fill.
                wanted = self.capital//(2*episode.bars[t]["close"]) if target else held
                px = row["open"]
                qty = min(row["volume"]//100, wanted)
                if target:
                    qty = min(qty, cash//px)
                    if qty*px + self.charges(qty*px) > cash:
                        lo, hi = 0, qty
                        while lo < hi:
                            mid = (lo+hi+1)//2
                            if mid*px+self.charges(mid*px) <= cash:
                                lo = mid
                            else:
                                hi = mid-1
                        qty = lo
                if not wanted or qty<wanted:
                    unfilled += 1
                if qty:
                    gross = qty*px
                    charge = self.charges(gross)
                    fees += charge
                    turnover += gross
                    fills += 1
                    held += qty if target else -qty
                    cash += (-gross if target else gross) - charge
            value = held*row["close"]
            exit_cost = self.charges(value)
            equity = cash+value-exit_cost
            peak = max(peak,equity)
            dd = min(dd,100*(equity-peak)/peak)
            exposure += value
            rewards.append(100*(equity-previous)/self.capital)
            previous = equity
        # Reserve the closing haircut once. Do not report an invented sale as an observed fill.
        profit = previous-self.capital
        return rewards, dict(day=episode.date, profit=profit, return_pct=100*profit/self.capital,
            max_drawdown_pct=dd, costs=fees+exit_cost, estimated_exit_cost=exit_cost,
            turnover=turnover, fills=fills, unfilled=unfilled, held=held,
            exposure_pct=100*exposure/(len(rewards)*self.capital))


def reference(episode, strategy):
    if strategy=="cash":
        return lambda t, held: CASH
    if strategy=="hold":
        return lambda t, held: LONG
    if strategy=="rule":
        # Require both short and three-bar momentum to enter. A falling close exits.
        def rule(t, held):
            r1, r3 = episode.features[t][:2]
            if r1 < 0:
                return CASH
            return LONG if r1>0 and r3>0 else held
        return rule
    raise ValueError("지원하지 않는 비교 전략입니다.")


def summary(strategy, reports, capital):
    total = capital*len(reports)
    profit = sum(r["profit"] for r in reports)
    return dict(strategy=strategy, days=reports, return_pct=100*profit/total, profit=profit,
                max_drawdown_pct=min(r["max_drawdown_pct"] for r in reports),
                costs=sum(r["costs"] for r in reports),
                turnover_pct=100*sum(r["turnover"] for r in reports)/total,
                exposure_pct=mean(r["exposure_pct"] for r in reports),
                fills=sum(r["fills"] for r in reports),
                unfilled=sum(r["unfilled"] for r in reports))
