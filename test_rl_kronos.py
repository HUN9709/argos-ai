"""Offline tests of the 4.6-M inference boundary. Never fetch models in this suite."""
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import rl_kronos as k


def session(date="2026-12-18",n=10):
    start = datetime.fromisoformat(date+"T09:05:00+09:00")
    return dict(date=date,bars=[dict(ts=(start+timedelta(minutes=5*i)).isoformat(),open=1000+i,
                                      high=1010+i,low=990+i,close=1003+i,volume=900+i)
                                for i in range(n)])


def example():
    return dict(config=dict(kronos="small",interval=5),days=[session(),session("2026-12-21",9)])


def stub(xs, stamps):
    return [(x[-1][3]-x[0][3])/x[0][3] for x in xs]


class AssetTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.raw = b"fixture"
        files = {"config.json":(7,sha256(self.raw).hexdigest()),"model.safetensors":(7,sha256(self.raw).hexdigest())}
        spaces = k._names("small")
        manifest = patch.dict(k.ASSETS, {s:("fixed",files) for s in spaces},clear=True)
        manifest.start()
        self.addCleanup(manifest.stop)
        for name in spaces:
            location = self.root/name
            location.mkdir()
            for file in files:
                (location/file).write_bytes(self.raw)

    def test_fixed_file_paths_and_content(self):
        self.assertTrue(k.available(self.root,"small"))
        self.assertFalse(k.available(self.root,"../other"))
        self.assertEqual(k._verified(self.root,k.TOKENIZER,"model.safetensors"),self.raw)
        with self.assertRaises(ValueError):
            k._names("Kronos-base")

    def test_digest_rejects_equal_length_corruption(self):
        (self.root/k.TOKENIZER/"model.safetensors").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError,"체크섬"):
            k._verified(self.root,k.TOKENIZER,"model.safetensors")

    def test_short_file_fails_readiness(self):
        (self.root/k.TOKENIZER/"config.json").write_bytes(b"x")
        self.assertFalse(k.available(self.root,"small"))
        with self.assertRaisesRegex(ValueError,"체크섬"):
            k.predict(example(),None,lambda *args:None,model_root=self.root,device="cpu")

    def test_invalid_device_never_uses_cpu_fallback(self):
        with self.assertRaises(ValueError):
            k.SharedPredictor(self.root,"small",device="other")


class WindowTests(TestCase):
    def evaluate(self,days,model=stub):
        source,batches = k._window_data(days,5)
        return k._evaluate(source,batches,model,lambda *args:None)

    def test_hour_and_volume_values(self):
        data, groups = k._window_data([session(n=9)],5)
        prices, stamps = data[0]
        self.assertEqual(stamps[0],[5,9,4,18,12])
        self.assertEqual(prices[0],[1000,1010,990,1003,900,900*1000.75])
        self.assertEqual(groups,{8:[(0,7)],9:[(0,8)]})

    def test_no_future_values_and_day_boundary_reset(self):
        days = example()["days"]
        rows, count, _ = self.evaluate(days)
        days[0]["bars"][-1]["close"] += 2
        changed, _, _ = self.evaluate(days)
        self.assertEqual(count,5)
        self.assertEqual(rows[1][:7],[0.]*7)
        self.assertEqual(changed[1],rows[1])
        self.assertNotEqual(changed[0][-1],rows[0][-1])
        self.assertEqual(changed[0][:-1],rows[0][:-1])

    def test_contiguous_time_and_well_formed_prices(self):
        for field,value in [("ts","2026-12-18T09:06:00+09:00"),("ts","2026-12-18T09:05:00+00:00"),
                            ("ts","2026-12-18T09:05:01+09:00"),("open",True),("low",1111),("volume",-1)]:
            with self.subTest(field=field),self.assertRaises(ValueError):
                day = session()
                day["bars"][0][field] = value
                k._window_data([day],5)
        for interval in (True, 0, 10, 16):
            with self.subTest(interval=interval),self.assertRaises(ValueError):
                k._window_data([session()],interval)
        with self.assertRaises(ValueError):
            k._window_data([session(),session()],5)

    def test_day_windows_capped_and_batches_bounded(self):
        seen = []
        def inspect(windows,times):
            self.assertLessEqual(len(windows),k.BATCH)
            self.assertEqual(len(times),len(windows))
            self.assertTrue(all(len(w)==len(windows[0])<=64 for w in windows))
            seen.append(len(windows))
            return stub(windows,times)
        result, count, calls = self.evaluate([session(n=101)],inspect)
        self.assertEqual(len(result[0]),101)
        self.assertEqual(count,94)
        self.assertEqual(calls,len(seen))
        self.assertIn(32,seen)
        self.assertAlmostEqual(result[0][-1],63/1040)

    def test_model_errors_and_stop_propagate(self):
        for illegal in ([],[float("inf")]):
            with self.assertRaises(ValueError):
                self.evaluate([session()],lambda *args:illegal)
        with self.assertRaises(InterruptedError):
            source,batches=k._window_data([session()],5)
            def interrupt(percent,message):
                raise InterruptedError
            k._evaluate(source,batches,stub,interrupt)

    def test_prediction_metadata_safe_for_shared_ppo_inputs(self):
        log = []
        with patch.object(k,"available",return_value=True),patch.object(k,"SharedPredictor") as model:
            model.return_value.engine = stub
            result, meta = k.predict(example(),None,lambda pct,_:log.append(pct),model_root=None,device="cpu")
            model.assert_called_once()
        self.assertEqual(sum(len(x) for x in result),19)
        self.assertEqual(log,sorted(log))
        self.assertEqual(log[-1],100)
        self.assertEqual(meta["forecasts"],5)
        self.assertEqual(meta["model"],"Kronos-small")
        self.assertEqual(meta["horizon"],1)
        self.assertEqual(set(meta["revisions"]),{k.TOKENIZER,"Kronos-small"})
        self.assertEqual(len(meta["forecast_id"]),64)

    def test_shared_batch_and_warmup(self):
        shared = k.SharedPredictor.__new__(k.SharedPredictor)
        calls = []
        def invoke(w,t):
            calls.append(len(w))
            return stub(w,t)
        shared.engine=invoke
        bars = session()["bars"]
        watch = {f"{i:06d}":bars for i in range(20)}
        answer = shared.predict_batch(watch)
        self.assertEqual(calls,[20])
        self.assertEqual(set(answer),set(watch))
        self.assertEqual(len(set(answer.values())),1)
        self.assertIsNone(shared.predict_batch({"005930":bars[:7]})["005930"])
        self.assertEqual(calls,[20])
        for wrong in ({},dict(watch,extra=bars),{"AAPL":bars},{"005930":[]}):
            with self.assertRaises(ValueError):
                shared.predict_batch(wrong)
