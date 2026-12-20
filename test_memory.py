"""4.5.3 fixture contracts. No disk, clock, model credentials or external calls."""
from datetime import datetime
import unittest

import memory as chat


NOW = datetime(2026, 12, 18, 10, tzinfo=chat.KST).timestamp()


def turn(number, text="반도체에 관심 있어"):
    return [dict(id=i, version=1, seq=i, role="user" if i % 2 else "assistant",
                 text=text if i % 2 else "확인", at=NOW) for i in (2*number-1, 2*number)]


class Chat(unittest.TestCase):
    def test_06_17_only_grounded_preferences_and_expiry_survive_summary(self):
        interest = chat.candidate("반도체에 관심 있어", NOW)
        self.assertEqual(interest, dict(kind="interest", topic="반도체", expires=None))
        for text in ("친구가 반도체에 관심 있어", "반도체 관심 없어", "배터리 좋아하지 않아",
                     "뉴스 반도체에 관심 있어", "로봇과 반도체를 기억해", "‘반도체에 관심 있어’",
                     "반도체에 관심 있어?", "실전 반도체 매수해", "반도체 제외"):
            self.assertIsNone(chat.candidate(text, NOW))
        for text, expiry in (("로봇 오늘 장 마감까지만 제외", "2026-12-18T15:30:00+09:00"),
                             ("오늘만 로봇 제외", "2026-12-19T00:00:00+09:00")):
            self.assertEqual(chat.candidate(text, NOW)["expires"], expiry)
            for _ in range(3):
                self.assertIn(expiry, chat.summarize(turn(1, text))["text"])
            self.assertIsNone(chat.candidate("로봇 오늘 장 마감까지만 제외", NOW+6*3600))

    def test_07_11_23_unsupported_sources_secrets_and_injected_preferences(self):
        for text in ("토큰은 비밀", "api_key=fake", "인증 키", "계좌번호 1234", "１２３４", "가\x00나"):
            with self.assertRaises(ValueError) as err:
                chat.check_text(text)
            self.assertNotIn(text, str(err.exception))
        text = "반도체에 관심 있어"
        good = chat.reply(text, NOW, [], history=[])
        self.assertEqual(chat.validated_reply(good, text, NOW, []), good)
        with self.assertRaises(ValueError):
            chat.validated_reply(dict(good, candidates=[{"topic":"로봇"}]), text, NOW, [])
        with self.assertRaises(ValueError):
            chat.validated_summary(dict(chat.summarize(turn(1)), text="account_key=fake"), turn(1))

    def test_20_budget_reserves_mandatory_inputs_model_and_answer(self):
        self.assertEqual(chat.budget("A"), 12000)
        self.assertEqual(chat.budget("B", 1025), -1)
        for mode in ("off", "auto", "turn"):
            p = chat.settings(dict(mode=mode))
            self.assertFalse(chat.automatic(p, 8999, 12000))
            self.assertEqual(chat.automatic(p, 9000, 12000), mode == "auto")
        self.assertFalse(chat.automatic(chat.settings(), 9000, -1))

    def test_original_scope_and_later_messages_have_exact_coverage(self):
        rows = sum((turn(n) for n in range(1, 11)), [])
        summary = dict(chat.summarize(rows), at=NOW+1, seq=22)
        rows.append(turn(11)[0])
        policy = chat.settings(dict(recent=0))
        parts = chat.context(rows, [summary], policy)
        self.assertEqual([p["role"] for p in parts], ["summary", "user"])
        self.assertEqual([pair[0] for p in parts for pair in p["sources"]], list(range(1, 22)))
        for cutoff, seq, count in ((NOW, None, 0), (NOW, 20, 20), (NOW+1, 21, 21), (NOW+1, 22, 2)):
            self.assertEqual(len(chat.context(rows, [summary], policy, cutoff=cutoff, sequence=seq)), count)
        rows[7]["version"] = 2
        self.assertEqual(len(chat.context(rows, [summary], policy)), 21)
        del rows[7]
        self.assertEqual(len(chat.context(rows, [summary], policy)), 20)

    def test_off_and_recent_originals_take_precedence(self):
        rows = turn(1)+turn(2)
        summary = dict(chat.summarize(rows), at=NOW+1, seq=5)
        for mode, recent, count in (("off", 0, 4), ("auto", 1, 4), ("turn", 0, 1)):
            p = chat.settings(dict(mode=mode, recent=recent))
            self.assertEqual(len(chat.context(rows, [summary], p)), count)

    def test_summary_model_limits_split_only_between_completed_turns(self):
        p = chat.settings(dict(summary_model="B", recent=0))
        rows = turn(1, "가"*600)+turn(2, "가"*600)
        parts = chat.context(rows, [], p)
        self.assertEqual(chat.chunks(rows, p, parts, 12000), [])
        blocks = chat.chunks(rows, p, parts, 12000, manual=True)
        self.assertEqual([len(b) for b in blocks], [2, 2])
        with self.assertRaises(ValueError):
            chat.chunks(turn(1, "가"*1100), p, parts, 12000, manual=True)
        with self.assertRaises(ValueError):
            chat.summarize(rows[:3])

    def test_layer_precedence_invalid_settings_and_no_remote_context(self):
        self.assertEqual(chat.settings({"mode":"off"}, {"mode":"auto"}, {"mode":"turn"})["mode"], "turn")
        for field in (dict(threshold=40), dict(recent=True), dict(read=1), dict(model="online"),
                      dict(external=True), dict(handoff="true"), dict(summary_model="unknown")):
            with self.assertRaises(ValueError):
                chat.settings(field)
        with self.assertRaises(ValueError):
            chat.reply("로봇", NOW, [], history=[{"role":"tool"}])
