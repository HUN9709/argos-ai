"""학습 실험실에서 쓰는 모의 체결, 거래 비용과 미학습 상태 집계 검증."""
from copy import deepcopy
import unittest

import learning as q


class StudioLearningTests(unittest.TestCase):
    def setUp(self):
        self.frames = q._example()
        self.account = dict(cash=q.INITIAL_CASH, available=q.INITIAL_CASH, equity=q.INITIAL_CASH,
                            peak=q.INITIAL_CASH, reserved=0, positions={}, open_orders=[])
        self.costs = dict(fee_bps=10, tax_bps=20, slippage_bps=5)
        self.code = "005930"

    def step(self, index=0, account=None, target=1000, **options):
        return q.replay_step(self.frames[index], self.frames[index+1], account or self.account,
                             {self.code:target}, **dict(self.costs, **options))

    def test_legacy_fit_default_and_adverse_fill_change_q_values(self):
        frames = deepcopy(self.frames)
        old = q.train([frames], 7, epochs=3)
        self.assertEqual(old, q.train([frames],7,epochs=3,slippage_bps=0))
        changed = q.train([frames],7,epochs=3,**self.costs)
        for key in ("model", "risk_model"):
            self.assertTrue(q.validate(changed[key]))
            self.assertNotEqual(old[key]["q"], changed[key]["q"])
        self.assertEqual(frames,self.frames)

    def test_buy_sell_reward_price_rounding_volume_and_costs(self):
        first, reward, (buy,) = self.step()
        self.assertEqual((buy["reference"],buy["price"],buy["qty"]),(90100,90146,10))
        self.assertEqual((buy["fee"],buy["tax"],buy["slippage"]),(901,0,460))
        self.assertEqual(reward[self.code], 10*(90500-90146)-901)
        self.assertEqual(first["equity"], self.account["equity"] + sum(reward.values()))
        self.assertFalse(self.account["positions"])
        self.frames[1]["ticks"][0]["volume"] = 3
        last, reward, (sale,) = self.step(1,first,0)
        self.assertEqual((sale["reference"],sale["price"],sale["qty"]),(90600,90554,3))
        self.assertEqual((sale["fee"],sale["tax"],sale["slippage"]),(271,543,138))
        self.assertEqual(last["positions"][self.code], 7)
        self.assertEqual(last["equity"], last["cash"] + 7*91000)
        self.assertEqual(last["equity"]-first["equity"],sum(reward.values()))

    def test_late_print_and_no_lookahead(self):
        tick = self.frames[0]["ticks"][0]
        tick["occurred"] = self.frames[0]["at"]
        self.assertEqual(self.step()[2],[])
        tick["occurred"] = tick["collected"]
        tick["available"] = self.frames[1]["at"]
        self.assertEqual(self.step()[2],[])

    def test_reject_costs_discontinuity_and_reserved_cash(self):
        for options in (dict(slippage_bps=True),dict(slippage_bps=-1),dict(slippage_bps=1001),
                        dict(tax_bps=10000),dict(fee_bps=-1)):
            with self.assertRaises(ValueError):
                self.step(**options)
            with self.assertRaises(ValueError):
                q.train([self.frames], 7, **dict(self.costs, **options))
        for account in (dict(self.account, available=q.INITIAL_CASH-1, reserved=1),
                        dict(self.account, positions={self.code:1})):
            with self.assertRaises(ValueError):
                self.step(account=account)
        self.frames.pop(1)
        with self.assertRaises(ValueError):
            self.step()

    def test_unseen_risk_counts_only_eligible_entries(self):
        model = q.train([self.frames], 7, epochs=1)["risk_model"]
        view = self.frames[0]["views"][self.code]
        proposal = dict(intent="target",target_bps=1000)
        self.assertTrue(q.state_known(model, view, self.account, True, proposal))
        self.assertIsNone(q.state_known(model, view, self.account, True, dict(intent="keep")))
        full = dict(self.account,positions={self.code:10})
        self.assertIsNone(q.state_known(model, view, full, True, proposal))
        view["bars"][-2]["volume"] *= 100
        self.assertFalse(q.state_known(model, view, self.account, True, proposal))
