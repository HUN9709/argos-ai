"""Offline, inference-only NeoQuasar Kronos forecasts for the ARGOS research worker."""
from datetime import datetime, timedelta
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from time import monotonic


# Official NeoQuasar assets. Config and safetensors digests from the immutable revisions.
TOKENIZER = "Kronos-Tokenizer-base"
ASSETS = {
    TOKENIZER: (
        "0e0117387f39004a9016484a186a908917e22426",
        {"config.json": (301, "2366e7ccfec76cbc19cf3c4c1b9c5d901be336ca1e83f2d2292c9bff381b77a2"),
         "model.safetensors": (15_842_368, "59d85f6af76a2c3b8240ea06cb21db4213b4eeca053f246b23e29cf832fc6bee")},
    ),
    "Kronos-small": (
        "901c26c1332695a2a8f243eb2f37243a37bea320",
        {"config.json": (228, "5e0f6a605d5f81b5c9b559fe5cf716a1acb041c744e6f41bd05b097b7a685396"),
         "model.safetensors": (98_980_656, "b082dfcbd8e8c142a725c8bbb99781802f38fec81210e13479effb32b3c3e020")},
    ),
    "Kronos-base": (
        "2b554741eca47781b64468546e77fef3e85130e6",
        {"config.json": (228, "77ebc3038b647709b92be002f801d72e1a385f4c8c2c5aa1cc6cf21fcfe44eb2"),
         "model.safetensors": (409_264_008, "abff193acab6db1a0368e9773e75799d11403b6d054ee6d5f0a11aeabc5f4b83")},
    ),
}
BAD_ASSETS = "Kronos 모델과 토크나이저의 설치 경로·버전·체크섬을 확인하세요."
MIN_CONTEXT = 8
MAX_CONTEXT = 64
BATCH = 32
VERSION = "argos-kronos.v1"


def _names(variant):
    if variant not in ("small", "base"):
        raise ValueError("Kronos 모델은 small 또는 base로 지정하세요.")
    return TOKENIZER, "Kronos-" + variant


def _file(root, name, filename):
    path = Path(root) / name / filename
    length, _ = ASSETS[name][1][filename]
    if (path.resolve() != path.absolute() or path.is_symlink() or not path.is_file()
            or path.stat().st_nlink != 1 or path.stat().st_size != length):
        raise ValueError(BAD_ASSETS)
    return path


def available(model_root, variant):
    """Fast readiness for the GUI. Inference also validates the actual bytes."""
    try:
        for name in _names(variant):
            for filename in ASSETS[name][1]:
                _file(model_root, name, filename)
        return True
    except (ValueError, OSError, RuntimeError):
        return False


def _verified(root, name, filename):
    try:
        path = _file(root, name, filename)
        size, digest = ASSETS[name][1][filename]
        with path.open("rb") as stream:
            raw = stream.read(size + 1)
        if len(raw) == size and sha256(raw).hexdigest() == digest:
            return raw
    except (OSError, RuntimeError):
        pass
    raise ValueError(BAD_ASSETS)


def _window_data(days, interval):
    """Group only equal-length windows. A forecast at i includes the just closed bar i."""
    error = "Kronos 입력은 날짜순 국내 확정 봉이어야 합니다."
    if (type(interval) is not int or interval not in (1,5,15)
            or type(days) is not list or not 1 <= len(days) <= 5000):
        raise ValueError(error)
    sources, grouped, previous = [], {}, ""
    for index, day in enumerate(days):
        date, bars = day["date"], day["bars"]
        if (type(date) is not str or date <= previous or type(bars) is not list
                or not 1 <= len(bars) <= 390):
            raise ValueError(error)
        previous = date
        stamps, values, last = [], [], None
        for i, row in enumerate(bars):
            at = datetime.fromisoformat(row["ts"])
            prices = [row[k] for k in ("open","high","low","close")]
            volume = row["volume"]
            if (at.utcoffset() != timedelta(hours=9) or at.date().isoformat() != date
                    or at.second or at.microsecond or last and at-last != timedelta(minutes=interval)
                    or not all(type(n) is int and 0 < n <= 10**10 for n in prices)
                    or max(prices) != prices[1] or min(prices) != prices[2]
                    or type(volume) is not int or not 0 <= volume <= 10**12):
                raise ValueError(error)
            last = at
            # Reproduce the official OHLCV fallback when turnover is unavailable.
            values.append([*prices, volume, volume*(sum(prices)/4)])
            stamps.append([at.minute, at.hour, at.weekday(), at.day, at.month])
            if i+1 >= MIN_CONTEXT:
                length = min(i+1,MAX_CONTEXT)
                grouped.setdefault(length, []).append((index, i))
        sources.append((values, stamps))
    return sources, grouped


def _evaluate(sources, grouped, forecast, progress):
    rows = [[0.]*len(values) for values, _ in sources]
    total = sum(len(index) for index in grouped.values())
    complete = calls = 0
    for length, indices in grouped.items():
        for start in range(0,len(indices),BATCH):
            group = indices[start:start+BATCH]
            windows, stamps = [], []
            for day, i in group:
                segment = slice(i+1-length, i+1)
                windows.append(sources[day][0][segment])
                stamps.append(sources[day][1][segment])
            predictions = forecast(windows, stamps)
            if len(predictions) != len(group) or not all(math.isfinite(n) for n in predictions):
                raise ValueError("Kronos 예측 결과의 크기와 숫자를 확인하세요.")
            for (day, i), result in zip(group, predictions):
                rows[day][i] = float(result)
            complete += len(group)
            calls += 1
            progress(5+95*complete//total, f"Kronos 다음 봉 예측 {complete:,}/{total:,}")
    return rows, total, calls


class SharedPredictor:
    """One frozen model for independent symbol observations, no live subscriptions."""
    def __init__(self, model_root, variant="small", *, device="cpu"):
        if device not in ("cpu","cuda"):
            raise ValueError("Kronos는 CPU와 CUDA를 지원합니다.")
        if not available(model_root, variant):
            raise ValueError(BAD_ASSETS)
        if __package__:
            from .rl_kronos_torch import Forecast
        else:
            from rl_kronos_torch import Forecast
        self.engine = Forecast(lambda key, filename: _verified(model_root,key,filename),
                               *_names(variant),device)

    def predict_batch(self, watch, *, interval=5):
        """One prediction per symbol at its latest completed bar. None during warm-up."""
        if type(watch) is not dict or not 1 <= len(watch) <= 20:
            raise ValueError("국내 관심 종목 1~20개를 지정하세요.")
        result = dict.fromkeys(watch)
        groups = {}
        for symbol, bars in watch.items():
            if (type(symbol) is not str or not re.fullmatch(r"[0-9]{6}",symbol)
                    or type(bars) is not list or not bars or len(bars)>390):
                raise ValueError("종목 코드와 일중 완성 봉을 확인하세요.")
            day = dict(date=bars[0]["ts"][:10],bars=bars)
            data, _ = _window_data([day], interval)
            if len(bars) >= MIN_CONTEXT:
                values, stamps = data[0]
                recent = min(len(bars),MAX_CONTEXT)
                groups.setdefault(recent, []).append((symbol, values[-recent:], stamps[-recent:]))
        for group in groups.values():
            symbols, windows, times = zip(*group)
            values = self.engine(windows,times)
            if len(values)!=len(group) or not all(math.isfinite(x) for x in values):
                raise ValueError("Kronos 예측 결과를 확인하세요.")
            result.update(zip(symbols, values))
        return result


def predict(payload, directory, progress, *, model_root, device):
    """Supply one fractional close return per bar, shared by all policies in this run."""
    config = payload["config"]
    names = _names(config["kronos"])
    if device not in ("cpu","cuda"):
        raise ValueError("Kronos는 CPU와 CUDA를 지원합니다.")
    if not available(model_root, config["kronos"]):
        raise ValueError(BAD_ASSETS)
    begin = monotonic()
    progress(0,"Kronos 확정 봉과 모델 확인")
    sources, grouped = _window_data(payload["days"],config["interval"])
    if not grouped:
        raise ValueError("Kronos 예측에 필요한 일중 연속 봉이 부족합니다.")
    model = SharedPredictor(model_root,config["kronos"],device=device)
    progress(5,"Kronos 체크섬 확인 완료")
    forecasts, count, calls = _evaluate(sources,grouped,model.engine,progress)
    revisions = {n: ASSETS[n][0] for n in names}
    hashes = {n: ASSETS[n][1]["model.safetensors"][1] for n in names}
    forecast_id = sha256(json.dumps(forecasts,allow_nan=False,separators=(",",":")).encode()).hexdigest()
    info = dict(version=VERSION,model=names[1],model_id=hashes[names[1]],revisions=revisions,
                sha256=hashes,forecast_id=forecast_id,device=device,context=MAX_CONTEXT,
                warmup=MIN_CONTEXT-1,horizon=1,decode="greedy",batch_size=BATCH,
                forecasts=count,batches=calls,elapsed_ms=round(1000*(monotonic()-begin)))
    return forecasts, info
