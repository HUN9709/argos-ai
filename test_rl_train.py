"""Synthetic, broker-free checks for the 4.6-M worker and the shared test ledger."""
from base64 import b64encode
from copy import deepcopy
from datetime import datetime, timedelta
from importlib.util import find_spec
import json
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
import unittest

import rl_market as market
import rl_train as trainer


def panel(**config):
    cfg = dict(source="demo",dataset="demo",symbol="005930",interval=5,capital=1_000_000,
               cost_bps=20,slip_bps=3,seed=11,model="both",epochs=3,threads=1,device="cpu",
               kronos="off",idle_only=False,ram_gb=4,vram_gb=2)
    cfg.update(config)
    days = []
    for i in range(5):
        start = datetime.fromisoformat("2026-12-14T09:00:00+09:00")+timedelta(days=i)
        bars = []
        for j in range(12):
            p = 5000 + 100*i + (6-abs(j-6))*(20 if i%2 else -20)
            end = start+timedelta(minutes=cfg["interval"]*(j+1))
            bars.append(dict(ts=end.isoformat(),open=p,close=p+10,low=p-5,high=p+15,volume=100000+j))
        days.append(dict(date=start.date().isoformat(),bars=bars))
    return dict(days=days,symbol=cfg["symbol"],data_id="c"*64,config=cfg,train_days=3)


def silent(percent,msg):
    assert type(percent) is int and 0<=percent<=100 and type(msg) is str


class LedgerTests(unittest.TestCase):
    def check_bad(self,payload):
        with self.assertRaises(ValueError):
            market.prepare(payload,None)

    def test_noncausal_or_duplicate_day_refused(self):
        d = panel()
        d["days"].reverse()
        self.check_bad(d)
        d["days"][1] = d["days"][0]
        self.check_bad(d)

    def test_gaps_wrong_clock_and_malformed_bar_rejected(self):
        for field,value in (("ts","2026-12-14T09:10:00Z"),("ts","2026-12-14T09:11:00+09:00"),
                            ("open",-1),("close",True),("high",3),("volume",1.0)):
            d = panel()
            d["days"][0]["bars"][1][field] = value
            self.check_bad(d)

    def test_reject_bad_training_span(self):
        for n in (False,0,5,6):
            d = panel()
            d["train_days"] = n
            self.check_bad(d)
        for config in (dict(cost_bps=-1),dict(epochs=True),dict(slip_bps=201),dict(model="other")):
            self.check_bad(panel(**config))

    def test_width_must_be_one_of_three_integer_choices(self):
        for width in (True,None,32.,0,64,257,"128"):
            self.check_bad(panel(width=width))

    def test_forecast_panel_alignment_and_finiteness(self):
        d = panel(kronos="small")
        valid = [[.01]*12 for _ in d["days"]]
        self.assertEqual(market.prepare(d,valid)[1].features[1][-1],1.)
        for f in (None,valid[:2],valid[:-1]+[[]],valid[:-1]+[[float("nan")]*12]):
            with self.assertRaises(ValueError):
                market.prepare(d,f)
        with self.assertRaises(ValueError):
            market.prepare(panel(),valid)

    def test_future_price_and_forecast_do_not_change_past(self):
        d = panel(kronos="small")
        f = [[.01]*12 for _ in d["days"]]
        sample = market.prepare(d,f)[0]
        d["days"][0]["bars"][6]["close"] += 2
        f[0][6] = -.03
        other = market.prepare(d,f)[0]
        self.assertEqual(sample.features[:6],other.features[:6])
        self.assertNotEqual(sample.features[6],other.features[6])
        self.assertEqual(sample.features[2],market.observation(sample.bars[:3],.01))

    def test_first_fill_next_open_last_bar_valuation_and_fees(self):
        d = panel(cost_bps=20,slip_bps=5)
        bars = d["days"][0]["bars"]
        # Decision at 5000, fill at 4000 and mark the remaining position at 4200.
        for i,px in enumerate((5000,4000,4200)):
            bars[i].update(open=px,high=px,low=px,close=px)
        del bars[3:]
        ep = market.prepare(d,None)[0]
        rewards, report = market.Ledger(d["config"]).settle(ep,market.reference(ep,"hold"))
        self.assertEqual(report["turnover"],400_000)
        self.assertEqual(report["estimated_exit_cost"],630)
        self.assertEqual(report["costs"],1230)
        self.assertEqual(report["profit"],20000-1230)
        self.assertEqual(report["fills"],1)
        self.assertAlmostEqual(sum(rewards),report["return_pct"])
        self.assertLess(report["max_drawdown_pct"],0)

    def test_buy_and_sell_limited_by_liquidity(self):
        d = panel()
        bars = d["days"][0]["bars"]
        del bars[4:]
        bars[1]["volume"] = 400
        bars[2]["volume"] = 100
        bars[3]["volume"] = 99
        ep = market.prepare(d,None)[0]
        r, s = market.Ledger(d["config"]).settle(ep,lambda t,h: int(t==0))
        self.assertEqual(s["fills"],2)
        self.assertEqual(s["unfilled"],3)
        self.assertEqual(s["held"],3)
        self.assertEqual(s["turnover"],4*bars[1]["open"]+bars[2]["open"])
        self.assertAlmostEqual(sum(r),s["return_pct"])

    def test_gap_shrinks_size_to_available_cash(self):
        d = panel()
        bars = d["days"][0]["bars"]
        bars[1].update(high=30000,open=30000)
        ep = market.prepare(d,None)[0]
        r, s = market.Ledger(d["config"]).settle(ep,market.reference(ep,"hold"))
        self.assertTrue(0 < s["held"] < 35)
        self.assertLessEqual(s["turnover"]+s["costs"]-s["estimated_exit_cost"],1_000_000)

    def test_cash_and_zero_volume_cannot_trade(self):
        d = panel()
        for b in d["days"][0]["bars"]:
            b["volume"] = 0
        ep = market.prepare(d,None)[0]
        for name in ("cash","hold","rule"):
            r,s = market.Ledger(d["config"]).settle(ep,market.reference(ep,name))
            self.assertEqual(s["fills"],0)
            self.assertEqual(s["costs"],0)
            self.assertEqual(r,[0.]*11)


@unittest.skipUnless(find_spec("torch"),"PPO 전용 학습 환경 필요")
class LearnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory(prefix="argos-ppo-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_smoke_both_policies_same_period_and_saved_replay(self):
        p = panel()
        immutable = deepcopy(p)
        events = []
        result = trainer.run(p,self.root,lambda pct,s:events.append(pct))
        self.assertEqual(events,sorted(events))
        self.assertEqual(events[-1],100)
        self.assertEqual(p,immutable)
        self.assertFalse(result["order_enabled"])
        self.assertEqual([r["strategy"] for r in result["rows"]],
                         ["cash","hold","rule","ppo","recurrent"])
        self.assertEqual([m["strategy"] for m in result["training"]],["ppo","recurrent"])
        for row in result["rows"]:
            self.assertEqual([r["day"] for r in row["days"]],[d["date"] for d in p["days"][3:]])
            self.assertEqual(row["profit"],sum(r["profit"] for r in row["days"]))
        for m in result["training"]:
            self.assertEqual(m["steps"],3*11*3)
            self.assertEqual(m["device"],"cpu")
            self.assertEqual(m["resumed_epochs"],0)
            net = trainer.load_policy(self.root/m["artifact"],expected_sha256=m["sha256"])
            self.assertFalse(net.training)
        restored = trainer.run(p,self.root,silent)
        self.assertEqual(result["rows"],restored["rows"])
        self.assertTrue(all(m["resumed_epochs"]==3 for m in restored["training"]))

    def test_deterministic_resume_after_second_trainer_interrupted(self):
        p = panel()
        complete = trainer.run(p,self.root/"full",silent)
        def cancel(pct,s):
            if pct>=60:
                raise InterruptedError
        with self.assertRaises(InterruptedError):
            trainer.run(p,self.root/"resumed",cancel)
        resumed = trainer.run(p,self.root/"resumed",silent)
        self.assertEqual([m["resumed_epochs"] for m in resumed["training"]],[3,1])
        self.assertEqual([m["sha256"] for m in resumed["training"]],
                         [m["sha256"] for m in complete["training"]])
        self.assertEqual(resumed["rows"],complete["rows"])

    def test_both_policies_updated_and_unaffected_by_validation(self):
        p = panel()
        trainer.run(p,self.root/"first",silent)
        p["days"][-1]["bars"][0]["close"] += 2
        trainer.run(p,self.root/"perturb",silent)
        p["config"]["epochs"] = 1
        trainer.run(p,self.root/"short",silent)
        for name in ("ppo","recurrent"):
            def weight(folder):
                return trainer._read(self.root/folder/(name+".policy.json"))["weights"]
            self.assertEqual(weight("first"),weight("perturb"))
            self.assertNotEqual(weight("first"),weight("short"))

    def test_single_models_and_forecast_integration(self):
        for name in ("ppo","recurrent"):
            p = panel(kronos="small",model=name,epochs=1)
            result = trainer.run(p,self.root/name,silent,forecasts=[[.001]*12]*5)
            self.assertEqual(len(result["rows"]),4)
            self.assertEqual(result["rows"][-1]["strategy"],name)

    def test_mismatched_or_damaged_checkpoint_is_never_loaded(self):
        p = panel(model="ppo")
        trainer.run(p,self.root,silent)
        path = self.root/"ppo.policy.json"
        before = path.read_bytes()
        with self.assertRaises(ValueError):
            trainer.load_policy(path,expected_sha256="0"*64)
        with self.assertRaises(ValueError):
            trainer.run(panel(model="ppo",seed=13),self.root,silent)
        (self.root/"ppo.json").write_bytes(b'{"invalid":true}')
        with self.assertRaises(ValueError):
            trainer.run(p,self.root,silent)
        self.assertEqual(before,path.read_bytes())

    def test_one_step_matches_batch_and_memory_resets(self):
        p = panel()
        trainer.run(p,self.root,silent)
        sample = market.prepare(p,None)[-1]
        for name in ("ppo","recurrent"):
            net = trainer.load_policy(self.root/(name+".policy.json"))
            torch = trainer._ppo().torch
            with torch.no_grad():
                logits,_ = net(torch.tensor([sample.features]))
            for _ in range(2):
                memory = None
                for i,features in enumerate(sample.features):
                    held = i%2
                    actions,memory = net.predict([features],[held],memory)
                    self.assertEqual(actions,[int(logits[0,i,held,:2].argmax())])
                    self.assertEqual(memory is None,name=="ppo")

    def test_gae_does_not_bootstrap_after_termination(self):
        ppo = trainer._ppo()
        g = ppo.advantages([1.,2.],[3.,4.])
        self.assertEqual(g[-1],-2.)
        self.assertAlmostEqual(g[0],1+ppo.GAMMA*4-3+ppo.GAMMA*ppo.GAE_LAMBDA*(-2.))

    def test_legacy_32_policy_and_checkpoint_without_width(self):
        old = trainer.run(panel(),self.root,silent)
        for name in trainer.POLICIES:
            for suffix in (".json",".policy.json"):
                path = self.root/(name+suffix)
                body = trainer._read(path)
                self.assertEqual(body.pop("width"),32)
                self.assertIsInstance(body["weights"]["head.2.bias"],list)
                trainer._write(path,body)
            self.assertEqual(trainer.load_policy(path).width,32)
        current = trainer.run(panel(width=32),self.root,silent)
        self.assertEqual(current["signature"],old["signature"])
        self.assertEqual(current["rows"],old["rows"])
        self.assertTrue(all(t["resumed_epochs"]==3 for t in current["training"]))

    def test_wider_models_use_the_requested_shape_and_round_trip(self):
        for width,counts in ((128,[18307,150403]),(256,[69379,595715])):
            folder = self.root/str(width)
            p = panel(width=width,epochs=1)
            result = trainer.run(p,folder,silent)
            self.assertEqual([info["parameters"] for info in result["training"]],counts)
            for info in result["training"]:
                net = trainer.load_policy(folder/info["artifact"],expected_sha256=info["sha256"])
                self.assertEqual(net.width,width)
                self.assertEqual(net.encoder[0].out_features,width)
                if net.recurrent:
                    self.assertEqual(net.memory.hidden_size,width)
            self.assertLess((folder/"recurrent.json").stat().st_size,10*1024**2)
            replay = trainer.run(p,folder,silent)
            self.assertTrue(all(t["resumed_epochs"]==1 for t in replay["training"]))
            self.assertEqual(result["rows"],replay["rows"])
            with self.assertRaises(ValueError):
                trainer.run(panel(width=32,epochs=1),folder,silent)

    def test_wide_policy_shape_length_and_finite_checks_survive_rehash(self):
        trainer.run(panel(width=128,model="ppo",epochs=1),self.root,silent)
        path = self.root/"ppo.policy.json"
        body = trainer._read(path)
        weight = body["weights"]["head.2.bias"]
        good = weight["f32le"]
        for shape,encoded in (([1,3],good),([3.],good),([3],"!"*16),([3],good[:-4]),
                              ([3],b64encode(bytes(11)).decode()),
                              ([3],b64encode(pack("<fff",0.,0.,float("nan"))).decode())):
            weight.update(shape=shape,f32le=encoded)
            trainer._write(path,body)
            with self.assertRaises(ValueError):
                trainer.load_policy(path)

    def test_wide_checkpoint_rejects_negative_second_moment(self):
        p = panel(width=128,model="ppo",epochs=1)
        trainer.run(p,self.root,silent)
        path = self.root/"ppo.json"
        body = trainer._read(path)
        moment = body["moments"]["head.2.bias"][1]
        moment["f32le"] = b64encode(pack("<fff",0.,-1.,0.)).decode()
        trainer._write(path,body)
        with self.assertRaises(ValueError):
            trainer.run(p,self.root,silent)

    def test_bad_shapes_and_hash(self):
        p = panel(model="ppo",epochs=1)
        trainer.run(p,self.root,silent)
        path = self.root/"ppo.policy.json"
        data = json.loads(path.read_text())
        data["body"]["weights"]["head.2.bias"] = [1.]
        path.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            trainer.load_policy(path)
        trainer._write(path,data["body"])
        with self.assertRaises(ValueError):
            trainer.load_policy(path)
