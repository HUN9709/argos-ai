"""Per-symbol gaps, receipt order, and training-time order eligibility."""
from datetime import datetime, timedelta
import unittest

import learning as q


A, B = "005930", "000660"


class LearningTiming(unittest.TestCase):
    def setUp(self):
        self.frames = q._example()
        for frame in self.frames:
            frame["required"] = []

    def test_sequence_is_checked_only_at_the_input_boundary(self):
        view = self.frames[0]["views"][A]
        cutoff = "2026-12-07T10:00:01.500000+09:00"
        view.update(input_cutoff=cutoff, cutoff_seq=7)
        bar = view["bars"][-1]
        bar["occurred"] = bar["occurred"].replace("00+", "00.000+")
        bar.update(available=cutoff.replace("500000", "5"), ingest_seq=7)
        self.assertIsNotNone(q._observe(view))
        bar["ingest_seq"] = 8
        self.assertIsNone(q._observe(view))
        bar.pop("ingest_seq")
        self.assertIsNone(q._observe(view))
        bar["available"] = cutoff.replace("500000", "499999")
        self.assertIsNotNone(q._observe(view))
        bar["available"] = cutoff.replace("500000", "500001")
        self.assertIsNone(q._observe(view))

    def test_skip_preorder_prints_then_use_first_ingested(self):
        frame = self.frames[0]
        frame["order_at"] = "2026-12-07T10:00:04+09:00"
        when = frame["order_at"].replace("04+", "04.000001+")
        tick = frame["ticks"][0]
        first = dict(tick, occurred=when, collected=when, available=when, ingest_seq=5, price=99)
        second = dict(first, ingest_seq=6, price=10, id="earlier-by-name")
        tied = dict(first, occurred=frame["order_at"], ingest_seq=1, price=33)
        frame["ticks"].extend([tied, dict(first, ingest_seq=False), second, first])
        self.assertEqual([t[2] for t in q._frame(frame)[3]], [99])
        frame["decision_at"] = when
        with self.assertRaises(ValueError):
            q._frame(frame)

    def test_optional_unavailable_for_entire_day_preserves_other_samples(self):
        for frame in self.frames:
            frame["views"][B]["ready"] = False
        fit = q.train([self.frames], 7, epochs=1)
        self.assertEqual(fit["stats"]["transitions"], 11)
        self.assertEqual(fit["stats"]["risk_transitions"], 11)
        for frame in self.frames:
            frame["required"] = [B]
        with self.assertRaises(ValueError):
            q.train([self.frames], 7, epochs=1)

    def test_optional_intermittent_gaps_keep_unaffected_transitions(self):
        for i, frame in enumerate(self.frames):
            frame["candidates"] = [A]
            if i % 2:
                frame["views"][B]["ready"] = False
        fit = q.train([self.frames], 7, epochs=1)
        # B has no pair of adjacent observations. Every transition belongs to A.
        self.assertEqual(fit["stats"]["transitions"], 11)
        self.assertEqual(fit["stats"]["risk_transitions"], 11)

    def test_held_or_newly_bought_symbol_gap_cannot_generate_account_reward(self):
        self.frames[1]["views"][B]["ready"] = False
        current, following = map(q._frame, self.frames[:2])
        for positions, targets in (({B: 1}, {}), ({}, {B: 1000})):
            account = dict(cash=9_000_000, available=9_000_000, equity=10_000_000,
                           peak=10_000_000, positions=positions)
            blocked, gains, _ = q._move(current, following, account, targets, 10, 20)
            self.assertIsNone(gains)
            self.assertEqual(blocked["missing"], {B})

    def test_clock_on_view_must_match_frozen_frame(self):
        frame = self.frames[0]
        view = frame["views"][A]
        view["input_cutoff"] = (datetime.fromisoformat(frame["at"]) + timedelta(seconds=1)).isoformat()
        self.assertIsNone(q._frame(frame))
        view["input_cutoff"] = frame["at"]
        view["cutoff_seq"] = 55
        self.assertIsNone(q._frame(frame))
