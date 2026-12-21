"""Immutable, role-specific references to verified Studio policies, never executable uploads."""
import hashlib
import json
import re

if __package__:
    from . import learning
else:
    import learning


ROLES = {"trade": ("model", "매매 Q"), "risk": ("risk_model", "규칙 + 위험 Q")}
KEY = re.compile(r"q:([0-9a-f]{32}):([0-9]{1,10}):(trade|risk):[0-9a-f]{64}")
_BAD = "학습 실행, 역할, 초기값과 검증된 정책 버전을 확인하세요."


def _require(ok):
    if not ok:
        raise ValueError(_BAD)


def identify(policy_id):
    match = KEY.fullmatch(policy_id) if type(policy_id) is str else None
    _require(match)
    return match[1], int(match[2]), match[3]


def describe(report, bundle, seed, role):
    """Bind a Studio run, training method and one portable table to an opaque selector."""
    _require(role in ROLES and type(seed) is int and seed in report["seeds"])
    name, title = ROLES[role]
    config, model = report["config"], bundle[name]
    learning.validate(model, role)
    _require(report["version"] == "argos-studio.v1" and report["verified"] is True
             and report["promoted"] is False and report["source"] in ("synthetic", "archive")
             and report["source"] == config["source"] and model["seed"] == seed
             and bundle["stats"]["epochs"] == config["epochs"]
             and all(model[k] == config[k] for k in ("fee_bps", "tax_bps"))
             and re.fullmatch("[0-9a-f]{32}", report["run_id"])
             and re.fullmatch("[0-9a-f]{64}", report["model_id"]))
    training = {k:config[k] for k in ("source", "epochs", "fee_bps", "tax_bps", "slippage_bps")}
    training.update(input_id=report["input_id"], through=report["days"]["train"][-1],
                    alpha=learning.ALPHA, gamma=learning.GAMMA,
                    reward="symbol-net-bps" if role == "trade" else "portfolio-net-bps-drawdown")
    ref = dict(run_id=report["run_id"], model_id=report["model_id"], role=role, seed=seed,
               digest=model["digest"], algorithm=learning.VERSION, training=training,
               markets=["KR"], currency="KRW", intervals=[5], features="q5m-9bit.v1",
               actions=list(learning.ACTIONS[role]), base="price-volume.v1" if role == "risk" else None)
    binding = hashlib.sha256(json.dumps(ref, sort_keys=True, separators=(",", ":"),
                                       allow_nan=False).encode()).hexdigest()
    ref["id"] = f"q:{report['run_id']}:{seed}:{role}:{binding}"
    data = "합성" if training["source"] == "synthetic" else "저장 시세"
    ref["name"] = f"{title} · {data} · 시드 {seed} · {report['run_id'][:8]}"
    return ref


def decide(model, view, account, rule):
    """An unseen state never falls back to another agent. Risk Q only reduces the fixed rule."""
    learning.validate(model)
    candidate = rule["intent"] == "target" and bool(rule["target_bps"])
    if model["kind"] == "trade":
        choice = learning.propose(model, view, account, candidate)
    else:
        choice = learning.reduce_risk(model, view, account, rule)
    known = learning.state_known(model, view, account, candidate, rule)
    return dict(choice, known=known)
