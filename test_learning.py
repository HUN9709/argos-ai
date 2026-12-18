"""Checks for the shared policy, the separate risk experiment and time boundaries."""
from copy import deepcopy
import json
import unittest

import learning as q


A, B = "005930", "000660"


def fresh(**overrides):
    return dict(dict(cash=10_000_000, available=10_000_000, equity=10_000_000,
                     peak=10_000_000, reserved=0, positions={}, open_orders=[]), **overrides)


def policy(kind, preferred, entry=True, held=0):
    """Force one action to test its guardrails without depending on a fitted maximum."""
    obs = q._observe(q._example()[0]["views"][A])
    key = q._state(obs, fresh(), held, entry)
    row = {action: int(action == preferred) for action in q.ACTIONS[kind]}
    model = dict(version=q.VERSION, kind=kind, seed=0, fee_bps=10, tax_bps=20, q={key:row})
    model["digest"] = q._digest(model)
    return model


class Learning(unittest.TestCase):
    def setUp(self):
        self.frames = q._example()
        self.view = self.frames[0]["views"][A]

    def test_seed_and_json_round_trip(self):
        snapshot = deepcopy(self.frames)
        result = q.train([self.frames], 7)
        repeat = q.train([self.frames], 7)
        self.assertEqual(result, repeat)
        self.assertEqual(snapshot, self.frames)
        self.assertNotEqual(q.train([self.frames], 19)["model"]["q"], result["model"]["q"])
        restored = json.loads(json.dumps(result, allow_nan=False, sort_keys=True))
        for name, kind in (("model","trade"), ("risk_model","risk")):
            self.assertTrue(q.validate(restored[name], kind))
            self.assertTrue(any(v != 0 for row in restored[name]["q"].values() for v in row.values()))
        self.assertEqual(result["stats"]["transitions"], 11*2*12)
        self.assertEqual(result["stats"]["risk_transitions"], 11*2*12)
        self.assertEqual(result["stats"]["skipped"], 0)
        self.assertEqual(q.propose(restored["model"], self.view, fresh(), True)["target_bps"], 1000)
        self.assertEqual(restored, result)

    def test_new_code_infers_without_training(self):
        model = q.train([self.frames], 7)["model"]
        expected = q.propose(model, self.view, fresh(), True)
        self.view["symbol"] = "123456"
        for bar in self.view["bars"] + self.view["minutes"]:
            bar["symbol"] = "123456"
        self.assertEqual(q.propose(model, self.view, fresh(), True), expected)
        self.view["minutes"].pop(0)
        self.assertEqual(q.propose(model, self.view, fresh(), True)["intent"], "missing")

    def test_invalid_or_future_windows_are_never_usable(self):
        model = policy("trade", "enter")
        for series in ("bars", "minutes"):
            for update in (dict(confirmed=False), dict(available=self.frames[1]["at"]),
                           dict(occurred=self.frames[1]["at"]), dict(symbol=B), dict(close=True),
                           dict(close=13), dict(market="NXT"),dict(volume=-1)):
                view = deepcopy(self.view)
                view[series][-1].update(update)
                self.assertEqual(q.propose(model,view,fresh(),True)["intent"], "missing")
        for update in (dict(at=self.frames[1]["at"]),dict(ready=False),dict(symbol="1")):
            self.assertEqual(q.propose(model,dict(self.view,**update),fresh(),True)["intent"],"missing")

    def test_gap_resets_account_and_discounted_reward(self):
        self.frames[5]["views"][B]["ready"] = False
        gap = q.train([self.frames], 7)
        cut = q.train([self.frames[:5], self.frames[6:]], 7)
        self.assertEqual(gap["stats"]["skipped"], 2)
        self.assertEqual(gap["stats"]["segments"], 2)
        self.assertEqual(gap["stats"]["transitions"], 9*2*12)
        self.assertEqual(gap["model"], cut["model"])
        self.assertEqual(gap["risk_model"], cut["risk_model"])
        self.frames.pop(5)
        missing = q.train([self.frames], 7)
        self.assertEqual(missing["stats"]["skipped"], 1)
        self.assertEqual(missing["model"], cut["model"])

    def test_unsorted_or_unusable_training_is_rejected(self):
        for segments in ([], [[self.frames[0]]], [[self.frames[1], self.frames[0]]],
                         [[self.frames[0],self.frames[2]]], [self.frames,self.frames]):
            with self.assertRaises(ValueError):
                q.train(segments, 3)
        for seed in (True, -1, 1.2):
            with self.assertRaises(ValueError):
                q.train([self.frames], seed)
        for args in (dict(epochs=0),dict(epochs=True),dict(fee_bps=-1),dict(tax_bps=9991)):
            with self.assertRaises(ValueError):
                q.train([self.frames], 0, **args)

    def test_decisions_ignore_extra_future_labels(self):
        original = q.train([self.frames], 3)
        self.view.update(next_close=987654321, test_return=300)
        self.view["bars"][-1]["signal"] = 1
        self.frames[-1]["ticks"][0]["price"] = 987654321
        self.assertEqual(q.train([self.frames], 3), original)

    def test_bad_model_is_rejected(self):
        model = policy("trade", "enter")
        with self.assertRaises(ValueError):
            q.reduce_risk(model, self.view, fresh(), {})
        for patch in (dict(seed=True), dict(digest="changed"), dict(version="other"),
                      dict(q={}),dict(kind="wrong"),dict(custom=True)):
            with self.assertRaises(ValueError):
                q.propose(dict(model,**patch), self.view, fresh(), True)
        for value in (float("nan"),float("inf"),True,2**54,77):
            changed = deepcopy(model)
            next(iter(changed["q"].values()))["enter"] = value
            with self.assertRaises(ValueError):
                q.validate(changed)

    def test_no_entry_without_eligibility_and_settled_funds(self):
        model = policy("trade","enter")
        self.assertIsNone(q.propose(model,self.view,fresh(),False)["target_bps"])
        self.assertIsNone(q.propose(model,self.view,fresh(available=0,reserved=10_000_000),True)["target_bps"])
        capped = fresh(positions={A:10})
        self.assertIsNone(q.propose(model,self.view,capped,True)["target_bps"])
        for account in (fresh(reserved=1),fresh(positions={A:11}),
                        fresh(open_orders=[dict(symbol=A,status="OPEN")]),
                        fresh(open_orders=[dict(symbol=B,status="UNKNOWN")])):
            self.assertEqual(q.propose(model,self.view,account,True)["intent"], "missing")

    def test_exit_requires_holding_but_not_candidate_membership(self):
        model = policy("trade","exit",entry=False,held=3)
        self.assertIsNone(q.propose(model,self.view,fresh(),False)["target_bps"])
        held = fresh(positions={A:3})
        self.assertEqual(q.propose(model,self.view,held,False)["target_bps"],0)

    def test_risk_is_independent_and_never_increases_the_target(self):
        for action, allowed in (("veto",None), ("half",500), ("pass",1000)):
            risk = policy("risk",action)
            for intent in ("missing","keep"):
                proposal = dict(intent=intent,target_bps=None,reason="test")
                self.assertEqual(q.reduce_risk(risk,self.view,fresh(),proposal),proposal)
            proposal = dict(intent="target",target_bps=0,reason="test")
            self.assertEqual(q.reduce_risk(risk,self.view,fresh(positions={A:2}),proposal),proposal)
            result = q.reduce_risk(risk,self.view,fresh(),dict(intent="target",target_bps=1000))
            self.assertEqual(result["target_bps"], allowed)
            self.assertEqual(result["intent"], "keep" if action=="veto" else "target")
            for target in (None,True,1001,0.5,-1):
                bad = dict(intent="target",target_bps=target)
                self.assertEqual(q.reduce_risk(risk,self.view,fresh(),bad)["intent"],"missing")

    def test_trade_costs_and_volume_enter_reward_once(self):
        self.frames[0]["ticks"][0]["volume"] = 2
        start,end = map(q._frame,self.frames[:2])
        nxt, gains, fills = q._move(start,end,fresh(),{A:1000},10,20)
        self.assertEqual((fills,nxt["positions"][A],nxt["cash"]),(1,2,9_819_620))
        self.assertEqual((gains[A],nxt["equity"]),(620,10_000_620))
        held = fresh(positions={A:2},cash=9_820_000,available=9_820_000)
        nxt, gains, fills = q._move(start,end,held,{A:0},10,20)
        self.assertEqual((fills,gains[A],nxt["equity"]),(1,-340,9_999_660))
        self.assertEqual(nxt["positions"][A],0)

    def test_only_first_executable_stream_print_is_eligible(self):
        frame = self.frames[0]
        tick = frame["ticks"][0]
        for patch in (dict(occurred=frame["at"]), dict(source="backfill"),
                      dict(available=self.frames[1]["at"]),dict(market="NXT"),dict(volume=0)):
            changed = dict(frame,ticks=[dict(tick,**patch)])
            self.assertEqual(q._frame(changed)[3],[])
        other = dict(tick,id="later",price=1,available="2026-12-07T10:00:03+09:00")
        tape = q._frame(dict(frame,ticks=[other,tick]))[3]
        self.assertEqual([x[2] for x in tape],[90100])
