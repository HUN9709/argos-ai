import unittest

import theme_intent as adapter


class ThemeIntent(unittest.TestCase):
    def test_market_and_subject_in_chat(self):
        self.assertEqual(adapter.parse("미국 주식 중에서 양자컴퓨터 테마 하나 만들어줘."),
                         dict(topic="양자컴퓨터", market="US", exclude=[]))
        self.assertEqual(adapter.parse("국내 양자 컴퓨팅 테마를 만들어 줘")["topic"], "양자컴퓨터")
        self.assertEqual(adapter.parse("AI 반도체", "KR")["topic"], "AI 반도체")

    def test_both_markets_and_exclusions(self):
        self.assertEqual(adapter.parse("국내와 미국 IONQ, 005930 제외하고 반도체 테마 생성해줘"),
                         dict(topic="반도체", market="both", exclude=["IONQ","005930"]))
        self.assertEqual(adapter.parse("국내외 반도체 테마에서 005930만 제외해줘"),
                         dict(topic="반도체", market="both", exclude=["005930"]))

    def test_user_defined_local_subject_and_alias(self):
        self.assertEqual(adapter.parse("개인 관심주", "both")["topic"], "개인 관심주")
        self.assertEqual(adapter.label("  관찰   2 · 단기  "), "관찰 2 · 단기")

    def test_ambiguous_or_untrusted_market_fails_closed(self):
        for text, market in (("양자컴퓨터", ""), ("국내 반도체", "US"),
                             ("미국 로봇", "both"), ("로봇", "EVERYWHERE")):
            with self.assertRaises(ValueError):
                adapter.parse(text, market)

    def test_operational_phrases_are_never_a_command(self):
        for text in ("친구가 반도체 테마 만들라고 했어", "양자컴퓨터 매수해", "주문 권한 줘",
                     "양자컴퓨터 테마 취소", "양자컴퓨터 테마 만들지 마", "뉴스 기사 반도체",
                     "로봇 제외하고", "양자컴퓨터 테마 대신 반도체 테마", "실전 잔고"):
            with self.assertRaises(ValueError):
                adapter.parse(text, "US")

    def test_invalid_input_never_appears_in_errors(self):
        for text in ["TestKey123", "123456789", "sk-abc", "ghp_Fake01", "인증토큰",
                     "A"*40, "양자\n컴퓨터", "<hello>", "", None]:
            for fn in (adapter.label, lambda x: adapter.parse(x, "US")):
                with self.assertRaises(ValueError) as err:
                    fn(text)
                if text:
                    self.assertNotIn(text, str(err.exception))
