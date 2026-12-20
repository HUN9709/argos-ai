"""Standalone regular-session input and settlement contract."""
from datetime import datetime, timedelta
import json
import unittest

import learning as q


SYMBOL = "980001"


def examples(interval):
    start = datetime.fromisoformat("2022-01-03T09:30:00+09:00")
    frames = []
    for i in range(3):
        at = start + timedelta(minutes=i*interval)

        def bar(minutes_ago):
            stamp = (at-timedelta(minutes=minutes_ago)).isoformat()
            price = 1000+i*interval-minutes_ago
            return dict(kind="bar", confirmed=True, symbol=SYMBOL, market="KRX", day=stamp[:10],
                        occurred=stamp, collected=stamp, available=stamp, close=price, volume=price)

        clock = dict(at=at.isoformat(), data_version=q.REGULAR, interval_minutes=interval)
        view = dict(clock, symbol=SYMBOL, ready=True,
                    bars=[bar(j) for j in (10,5,0)], minutes=[bar(j) for j in (2,1,0)])
        frames.append(dict(clock, views={SYMBOL:view}, candidates=[SYMBOL]))
    return frames


class RegularLearning(unittest.TestCase):
    def test_carry_marks_gap_and_resets_at_epoch_and_policy_boundaries(self):
        first = examples(5)
        second = json.loads(json.dumps(first).replace("2022-01-03","2022-01-04"))
        for frame in second:
            for window in ("bars","minutes"):
                for bar in frame["views"][SYMBOL][window]:
                    bar["close"] += 110
        seen = []

        def settle(current, following, account, targets):
            seen.append((account["equity"],account["positions"].get(SYMBOL,0)))
            change = following[1][SYMBOL][0]-current[1][SYMBOL][0]
            value = account["equity"]+change
            cash = value-following[1][SYMBOL][0]
            return (dict(account,positions={SYMBOL:1},cash=cash,available=cash,equity=value,peak=value),
                    {SYMBOL:change},1)

        q.train([first,second], 7, epochs=2, settle=settle)
        self.assertEqual(seen,[(q.INITIAL_CASH+change, int(change>0)) for change in (0,5,110,115)]*4)

    def test_both_policies_route_every_transition_to_the_supplied_ledger(self):
        for cadence in (1, 5, 15, 30):
            calls = []

            def settle(current, following, account, targets):
                self.assertIsNone(current[3])
                calls.append(following[0] - current[0])
                return account.copy(), {SYMBOL:0}, 0

            with self.subTest(interval=cadence):
                result = q.train([examples(cadence)], 7, epochs=1, settle=settle)
                self.assertEqual(calls, [timedelta(minutes=cadence)]*4)
                self.assertEqual(result["stats"]["usable_pairs"], 2)
                self.assertEqual(result["stats"]["skipped"], 0)
                self.assertEqual(result["stats"]["fills"], 0)

    def test_do_not_route_regular_data_through_single_tick_replay(self):
        frames = examples(5)
        with self.assertRaises(ValueError):
            q.train([frames], 7)
        with self.assertRaises(ValueError):
            q.replay_step(frames[0], frames[1], {}, {}, fee_bps=0, tax_bps=0, slippage_bps=0)
        with self.assertRaises(ValueError):
            q.train([q._example()], 7, settle=lambda *_: self.fail("unexpected settlement"))

    def test_no_mixed_cadences_or_backdoor_boolean(self):
        frames = examples(5)
        frames[2]["views"][SYMBOL]["interval_minutes"] = 1
        with self.assertRaises(ValueError):
            q._frame(frames[2])
        frames[2]["interval_minutes"] = 1
        with self.assertRaises(ValueError):
            q._episodes([frames], regular=True)
        for value in (0, True, "1", 1.0, 3, 60):
            with self.subTest(value=value), self.assertRaises(ValueError):
                q._frame(dict(frames[0], interval_minutes=value))

    def test_only_explicit_rolling_window_accepts_non_multiple_and_before_next_close(self):
        frame = examples(1)[1]
        view = frame["views"][SYMBOL]
        self.assertIsNotNone(q._observe(view))
        self.assertIsNone(q._observe(dict(view, data_version="older")))
        self.assertIsNone(q._observe(dict(view, interval_minutes=5)))
        self.assertIsNone(q._observe(dict(view, input_cutoff="2022-01-03T09:32:00+09:00")))
        view["minutes"][-1]["available"] = "2022-01-03T09:31:00.000001+09:00"
        self.assertIsNone(q._observe(view))
