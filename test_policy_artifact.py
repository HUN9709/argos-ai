"""Portable references to Studio's fixed trade and risk Q tables."""
from copy import deepcopy
import unittest

import learning
import policy_artifact as artifact


class ArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = learning.train([learning._example()], 7, epochs=2)
        cls.report = dict(run_id="a"*32, model_id="b"*64, input_id="c"*64,
                          seeds=[7], version="argos-studio.v1", verified=True, promoted=False,
                          source="synthetic", days={"train":["2026-12-07"]},
                          config=dict(epochs=2, fee_bps=10, tax_bps=20, slippage_bps=0, source="synthetic"))

    def test_references_pin_seed_role_run_and_training_configuration(self):
        trade = artifact.describe(self.report, self.bundle, 7, "trade")
        risk = artifact.describe(self.report, self.bundle, 7, "risk")
        self.assertEqual(artifact.identify(trade["id"]), ("a"*32,7,"trade"))
        self.assertEqual(trade["digest"], self.bundle["model"]["digest"])
        self.assertEqual(risk["digest"], self.bundle["risk_model"]["digest"])
        self.assertNotEqual(trade["training"]["reward"], risk["training"]["reward"])
        self.assertNotIn("q", trade)
        other = dict(self.report, model_id="d"*64)
        self.assertNotEqual(trade["id"], artifact.describe(other, self.bundle,7,"trade")["id"])

    def test_wrong_role_invalid_digest_and_review_pending_are_rejected(self):
        for changes in (dict(verified=False), dict(seeds=[9]), dict(promoted=True)):
            with self.assertRaises(ValueError):
                artifact.describe(dict(self.report, **changes), self.bundle, 7, "trade")
        for model in (self.bundle["risk_model"], dict(self.bundle["model"],digest="0"*64)):
            with self.assertRaises(ValueError):
                artifact.describe(self.report, dict(self.bundle,model=model),7,"trade")
        for token in ("q", "q:x:7:trade:", "q:"+("a"*32)+":7:both:"+("b"*64), None):
            with self.assertRaises(ValueError):
                artifact.identify(token)

    def test_inference_is_read_only_and_risk_cannot_expand_the_rule(self):
        original = deepcopy(self.bundle)
        view = learning._example()[0]["views"]["005930"]
        account = dict(positions={},open_orders=[],cash=10000000,available=10000000,
                       reserved=0,peak=10000000,equity=10000000)
        keep = dict(intent="keep", target_bps=None,reason="조건 미충족")
        risk = artifact.decide(self.bundle["risk_model"], view, account, keep)
        self.assertEqual(risk,dict(keep,known=None))
        entry = dict(intent="target", target_bps=1000,reason="진입")
        trade = artifact.decide(self.bundle["model"], view, account, entry)
        self.assertTrue(trade["known"])
        self.assertIn(artifact.decide(self.bundle["risk_model"], view, account, entry)["target_bps"],
                      (None,500,1000))
        self.assertEqual(self.bundle, original)
