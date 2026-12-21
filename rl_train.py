"""Local 4.6-M worker entry for CPU PPO and optional CUDA LSTM PPO.

One run trains policies using a shared, immutable market panel. All forecasts must
be known at the corresponding close. Never deserialize pickle or accept plugins.
"""
from base64 import b64decode, b64encode
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
from time import perf_counter
from uuid import uuid4

if __package__:
    from .rl_market import FEATURES, Ledger, prepare, reference, summary, valid_width
else:
    from rl_market import FEATURES, Ledger, prepare, reference, summary, valid_width


VERSION = "argos.ppo.v1"
POLICIES = ("ppo","recurrent")
_MIB = 1024*1024
# The widest LSTM has 595,715 weights and two equally sized Adam tensors.
_LIMITS = {"policy": {32:2,128:1,256:4}, "checkpoint": {32:2,128:3,256:10}}
_BAD = "저장한 정책 또는 체크포인트의 버전·입력·무결성이 다릅니다."


def _ppo():
    # Keep the Windows launcher and Q-table research free of native dependencies.
    if __package__:
        from . import rl_ppo
    else:
        import rl_ppo
    return rl_ppo


def _encode(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",",":")).encode("ascii")


def _digest(data):
    return sha256(_encode(data)).hexdigest()


def _require(ok):
    if not ok:
        raise ValueError(_BAD)


def _safe(path):
    _require(path.resolve() == path.absolute() and not path.is_symlink()
             and (not path.exists() or path.is_file() and path.stat().st_nlink == 1))


def _limit(body):
    width = body.get("width",32)
    _require(valid_width(width) and body["kind"] in _LIMITS)
    return _LIMITS[body["kind"]][width]*_MIB


def _write(path, body):
    _safe(path)
    raw = _encode(dict(body=body,digest=_digest(body)))
    _require(len(raw)<=_limit(body))
    temp = path.with_name(uuid4().hex+".tmp")
    try:
        with temp.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        _safe(path)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return sha256(raw).hexdigest()


def _read(path, expected=None):
    _safe(path)
    cap = max(_LIMITS["checkpoint"].values())*_MIB
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        _require(0 < size <= cap)
        raw = stream.read(size+1)
    _require(len(raw)==size)
    _require(expected is None or sha256(raw).hexdigest()==expected)
    try:
        obj = json.loads(raw)
        body = obj["body"]
        _require(type(body) is dict and size<=_limit(body) and obj["digest"] == _digest(body)
                 and body["version"] == VERSION
                 and body["strategy"] in POLICIES and body["features"] == list(FEATURES))
        return body
    except (KeyError,TypeError,ValueError,RecursionError,OverflowError):
        raise ValueError(_BAD) from None


def _pack(weight, width):
    value = weight.detach().cpu().contiguous()
    if width==32:
        return value.tolist()
    import numpy as np
    data = value.numpy().astype("<f4",copy=False)
    _require(np.isfinite(data).all())
    return dict(shape=list(data.shape),f32le=b64encode(data).decode("ascii"))


def _unpack(values, param, width):
    import numpy as np
    shape = list(param.shape)
    if width==32:
        # Legacy JSON arrays. Check every dimension before allocating a tensor.
        limit = float(np.finfo(np.float32).max)
        def valid(seq, dims):
            if not dims:
                return type(seq) in (int,float) and abs(seq)<=limit
            return type(seq) is list and len(seq)==dims[0] and all(valid(s,dims[1:]) for s in seq)
        _require(valid(values,shape))
        return np.array(values,dtype=np.float32)
    _require(type(values) is dict and values.keys()=={"shape","f32le"}
             and values["shape"]==shape and all(type(n) is int for n in values["shape"]))
    encoded = values["f32le"]
    size = 4*param.numel()
    _require(type(encoded) is str and len(encoded)==4*((size+2)//3))
    raw = b64decode(encoded,validate=True)
    _require(len(raw)==size)
    data = np.frombuffer(raw,dtype="<f4")
    _require(np.isfinite(data).all())
    return data.reshape(shape).astype(np.float32,copy=True)


def _params(net):
    return {name:_pack(weight,net.width) for name,weight in net.named_parameters()}


def _restore(ppo, net, body, optimizer=None):
    torch = ppo.torch

    def tensor(values, param, *, nonnegative=False):
        data = _unpack(values,param,net.width)
        if nonnegative:
            _require(data.min()>=0)
        return torch.from_numpy(data).to(param.device)

    try:
        names = set(dict(net.named_parameters()))
        _require(body.get("width",32)==net.width and type(body["weights"]) is dict
                 and body["weights"].keys()==names)
        if optimizer is not None:
            _require(type(body["moments"]) is dict and body["moments"].keys()==names
                     and type(body["step"]) is int and body["step"]>0)
        with torch.no_grad():
            for name,param in net.named_parameters():
                param.copy_(tensor(body["weights"][name], param))
                if optimizer is not None:
                    m,v = body["moments"][name]
                    optimizer.state[param] = dict(step=torch.tensor(float(body["step"])),
                        exp_avg=tensor(m,param), exp_avg_sq=tensor(v,param,nonnegative=True))
    except (KeyError,TypeError,ValueError,RecursionError,OverflowError):
        raise ValueError(_BAD) from None


def load_policy(path, device="cpu", expected_sha256=None):
    """Read one supported architecture. Only validated numeric tensors."""
    body = _read(Path(path), expected_sha256)
    _require(body["kind"]=="policy" and device in ("cpu","cuda"))
    ppo = _ppo()
    if device=="cuda":
        # A single-symbol LSTM and a reordered batch must agree on their hidden
        # state. cuDNN's mixed TF32 path can drift for different batch sizes.
        ppo.torch.backends.cudnn.allow_tf32 = False
    net = ppo.ActorCritic(len(FEATURES),body["strategy"]=="recurrent",body.get("width",32)).to(device)
    _restore(ppo,net,body)
    return net.eval()


def _checkpoint(path, net, optimizer, meta):
    moments, steps = {}, set()
    for name,param in net.named_parameters():
        state = optimizer.state[param]
        steps.add(int(state["step"].item()))
        moments[name] = [_pack(state[k],net.width) for k in ("exp_avg","exp_avg_sq")]
    _require(len(steps)==1)
    _write(path,dict(meta,kind="checkpoint",weights=_params(net),moments=moments,step=steps.pop()))


def _chunks(episodes):
    # Split only between independent days, never inside a recurrent trajectory.
    batch, size = [], 0
    for ep in episodes:
        n = len(ep.features)
        if batch and (len(batch)>=16 or size+n>2048):
            yield batch
            batch, size = [],0
        batch.append(ep)
        size += n
    if batch:
        yield batch


def _fit(ppo, name, cfg, sessions, ledger, directory, signature, notify):
    start = perf_counter()
    torch = ppo.torch
    device = cfg["device"] if name=="recurrent" else "cpu"
    seed, epochs = cfg["seed"], cfg["epochs"]
    torch.manual_seed(seed)
    net = ppo.ActorCritic(len(FEATURES),name=="recurrent",cfg.get("width",32)).to(device)
    optimizer = torch.optim.Adam(net.parameters(),lr=ppo.LR,eps=1e-5,foreach=False)
    path = directory/(name+".json")
    meta = dict(version=VERSION,strategy=name,signature=signature,features=list(FEATURES),width=net.width,
                seed=seed,epoch=0,steps=0,loss=0.)
    if path.exists():
        prior = _read(path)
        _require(prior["kind"]=="checkpoint" and prior.get("signature")==signature
                 and {"seed","steps","epoch","loss"}<=prior.keys()
                 and prior["strategy"]==name and prior["seed"]==seed
                 and type(prior["epoch"]) is int and 1<=prior["epoch"]<=epochs
                 and type(prior["steps"]) is int
                 and prior["steps"]==sum(len(ep.features) for ep in sessions)*prior["epoch"]
                 and prior.get("step")==sum(1 for _ in _chunks(sessions))*prior["epoch"]*ppo.EPOCHS
                 and type(prior["loss"]) is float and math.isfinite(prior["loss"]))
        _restore(ppo,net,prior,optimizer)
        meta.update(epoch=prior["epoch"],steps=prior["steps"],loss=prior["loss"])
    resumed = meta["epoch"]
    label = "Recurrent PPO" if name=="recurrent" else "PPO"
    notify(resumed,f"{label} 학습 준비 · {device.upper()}")
    for epoch in range(resumed,epochs):
        # All stochastic action samples and permutations derive from the epoch,
        # so resuming never requires executing user-controlled RNG state.
        rng = random.Random(seed*1000+epoch)
        order = sessions.copy()
        rng.shuffle(order)
        losses = []
        for batch in _chunks(order):
            notify(epoch,f"{label} {epoch+1}/{epochs}회 학습")
            _, x, paths = ppo.rollout(net,batch,ledger.settle,rng)
            losses.append(ppo.update(net,optimizer,x,paths))
            meta["steps"] += len(paths)
        meta.update(epoch=epoch+1,loss=sum(losses)/len(losses))
        _checkpoint(path,net,optimizer,meta)
        notify(epoch+1,f"{label} {epoch+1}/{epochs}회 저장")
    record = dict(strategy=name,device=device,width=net.width,epochs=epochs,steps=meta["steps"],
                  parameters=sum(p.numel() for p in net.parameters()),loss=meta["loss"],
                  resumed_epochs=resumed,seconds=round(perf_counter()-start,6))
    return net.eval(),meta,record


def _evaluate(ppo, net, sessions, ledger):
    reports = []
    for batch in _chunks(sessions):
        scores, _, _ = ppo.rollout(net,batch,ledger.settle)
        reports.extend(scores)
    return reports


def run(payload, directory, progress, *, forecasts=None):
    """Train only on the leading sessions, then compare on the untouched later sessions."""
    directory = Path(directory)
    _require(directory.absolute()==directory.resolve() and not directory.is_symlink())
    directory.mkdir(parents=True,exist_ok=True)
    cfg = payload["config"]
    episodes = prepare(payload,forecasts)
    n = payload["train_days"]
    train, test = episodes[:n], episodes[n:]
    ledger = Ledger(cfg)
    _require(type(cfg["threads"]) is int and 1<=cfg["threads"]<=128)
    progress(0,"학습 구간과 관측값 검사")
    ppo = _ppo()
    torch = ppo.torch
    torch.set_num_threads(cfg["threads"])
    if cfg["device"]=="cuda" and not torch.cuda.is_available():
        raise ValueError("요청한 CUDA 장치를 사용할 수 없습니다.")
    if cfg["device"]=="cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
    # Signatures include the actual panel, not only a user-facing dataset ID.
    # Resource thresholds and idle scheduling do not alter training semantics.
    inputs = {k:v for k,v in cfg.items() if k not in ("ram_gb","vram_gb","idle_only")}
    if inputs.get("width")==32:
        # Before configurable widths, the implicit 32 was absent from the signature.
        del inputs["width"]
    signature = _digest([VERSION, str(torch.__version__), payload["data_id"], inputs,
                         payload["days"], n, forecasts])
    names = list(POLICIES) if cfg["model"]=="both" else [cfg["model"]]
    trained = []
    for i,name in enumerate(names):
        def notify(done,msg):
            progress(int(90*(i+done/cfg["epochs"])/len(names)),msg)
        trained.append(_fit(ppo,name,cfg,train,ledger,directory,signature,notify))

    progress(91,"같은 검증 구간에서 현금·보유·규칙 대조")
    rows, warnings = [], []
    for name in ("cash","hold","rule"):
        reports = [ledger.settle(ep,reference(ep,name))[1] for ep in test]
        rows.append(summary(name,reports,ledger.capital))
    metrics = []
    for i,(net,meta,record) in enumerate(trained):
        name = record["strategy"]
        progress(92+i*3,"검증 구간의 순손익과 비용 재계산")
        reports = _evaluate(ppo,net,test,ledger)
        row = summary(name,reports,ledger.capital)
        rows.append(row)
        if not row["fills"]:
            warnings.append(("PPO" if name=="ppo" else "Recurrent PPO") +
                            " 검증 구간에 체결이 없어 성과 판정을 보류합니다.")
        dest = directory/(name+".policy.json")
        body = dict(meta,kind="policy",weights=_params(net),kronos=cfg["kronos"],
                    interval=cfg["interval"],symbol=payload["symbol"])
        digest = _write(dest,body)
        restored = load_policy(dest,device=record["device"],expected_sha256=digest)
        _require(_evaluate(ppo,restored,test,ledger)==reports)
        metrics.append(dict(record,artifact=dest.name,sha256=digest))
    progress(100,"정책 복원과 순손익 대조 완료")
    return dict(version=VERSION,signature=signature,rows=rows,warnings=warnings,training=metrics,
                order_enabled=False,
                assumptions=["매일 같은 원금·현금으로 시작하고 일평균 수익률과 최악 일중 낙폭을 계산합니다.",
                    "확정 봉에서 원금 50%의 진입 수량을 정하고 다음 봉 시가·거래량 1% 안에서 체결합니다.",
                    "왕복 비용을 양쪽에 나누고 매번 편도 슬리피지를 적용합니다. 잔여 보유는 매도 비용을 빼고 평가합니다."])
