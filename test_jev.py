"""Only a synthetic HTTP response and a dummy key are used in this suite."""
import io
import json
import unittest
from unittest.mock import patch

import jev


KEY = "dummy-jev-test-key"
FRAME = dict(symbol="005930", ts=1_800_000_000_123, price=94000, bid=93900, ask=94000,
             spread_bps=10.6, obi=.08, ofi=-40, microprice=93950.0, momentum_bps=10.1,
             context_bps=None, vwap=93544.5, strength=120, held=4)


def response(**override):
    answer = dict(type="choice", choice="BUY", confidence=.83,
                  probabilities={"BUY": .8, "HOLD": .15, "SELL": .05})
    answer.update(override)
    return dict(model="jev-1.16.0", answers={"action": answer}, usage=dict(input_tokens=75, output_tokens=1))


class Tests(unittest.TestCase):
    def setUp(self):
        self.connection = self.enterContext(patch.object(jev, "HTTPSConnection"))
        self.ctx = self.enterContext(patch.object(jev.ssl, "SSLContext"))
        self.http = self.connection.return_value
        self.reply = self.http.getresponse.return_value.__enter__.return_value
        self.reply.status = 200
        self.reply.headers.get_content_type.return_value = "application/json"
        self.reply.read.return_value = json.dumps(response()).encode("ascii")

    def denied(self, frame=FRAME, key=KEY):
        with self.assertRaises(ValueError) as error:
            jev.predict(key, frame)
        self.assertEqual(str(error.exception), jev._ERROR)
        self.assertNotIn(KEY, str(error.exception))
        self.assertIsNone(error.exception.__context__)

    def test_fixed_endpoint_body_and_clock(self):
        with patch.object(jev, "monotonic_ns", side_effect=[0, 7_000_001]):
            self.assertEqual(jev.predict(KEY, FRAME), dict(action="BUY", latency_ms=8))
        self.connection.assert_called_once_with("api.typesafe.ai", context=self.ctx.return_value, timeout=8)
        self.http.set_debuglevel.assert_called_once_with(0)
        self.http.request.assert_called_once()
        method, path, payload, headers = self.http.request.call_args.args
        self.assertEqual((method, path), ("POST", "/v1/systemone"))
        self.assertEqual(headers["Authorization"], "Bearer " + KEY)
        self.assertNotIn(KEY.encode("ascii"), payload)
        body = json.loads(payload)
        self.assertEqual(body["model"], "jev-1.16.0")
        self.assertEqual(body["state"], FRAME)
        self.assertEqual(body["questions"]["action"]["type"], "choice")
        self.assertEqual(set(body["questions"]["action"]["criteria"]), {"BUY", "HOLD", "SELL"})
        self.http.close.assert_called_once_with()

    def test_other_choices(self):
        frame = dict(FRAME, symbol="AAPL", held=10000)
        for action in ("HOLD", "SELL"):
            probabilities = {name: int(name == action) for name in ("HOLD", "SELL", "BUY")}
            result = response(choice=action, probabilities=probabilities, confidence=1)
            self.reply.read.return_value = json.dumps(result).encode()
            self.assertEqual(jev.predict(KEY, frame)["action"], action)

    def test_sensitive_or_invalid_input_never_sent(self):
        for key in ("", KEY + "\r\nX", "bad value", "한글", None, "005930"):
            self.denied(key=key)
        for revised in (dict(note=KEY), dict(symbol="12345678"), dict(held=-1),
                        dict(held=True), dict(held=10_001), dict(symbol="한글"), dict(ts=None),
                        dict(ts=0), dict(ts=True), dict(obi=float("nan")), dict(ask=float("inf")),
                        dict(ask=True), dict(context_bps=KEY), dict(ofi={"secret": KEY})):
            self.denied(dict(FRAME, **revised))
        self.denied({"symbol": "005930"})
        self.connection.assert_not_called()

    def test_reject_malformed_envelopes_and_choices(self):
        invalid = [
            {}, [], dict(response(), model="jev-latest"), dict(response(), answers={}),
            dict(response(), answers=dict(response()["answers"], extra={})),
            dict(response(), usage={}), dict(response(), usage=dict(input_tokens=False, output_tokens=2)),
            dict(response(), usage=dict(input_tokens=-1, output_tokens=0)), response(type="noul"),
            response(choice="buy"), response(choice="SELL"), response(confidence=1.01),
            response(confidence=True), response(confidence=None), response(confidence=float("nan")),
            response(probabilities={}), response(probabilities={"BUY": .9, "SELL": 0}),
            response(probabilities={"BUY": 1, "SELL": 0, "HOLD": False}),
            response(probabilities={"BUY": .9, "SELL": .3, "HOLD": .1}),
            response(probabilities={"BUY": .9, "SELL": .2, "HOLD": -.1}),
            response(probabilities={"BUY": .9, "SELL": 0, "HOLD": float("nan")}),
            response(raw=KEY),
        ]
        for body in invalid:
            self.reply.read.return_value = json.dumps(body).encode()
            self.denied()

    def test_limit_json_duplicates_and_encoding(self):
        good = self.reply.read.return_value
        for body in (b"{", b"\xff", b'{"model":"other",' + good[1:],
                     good + b" " * jev._MAX_BYTES, KEY.encode()):
            self.reply.read.return_value = body
            self.denied()
        self.reply.read.assert_called_with(jev._MAX_BYTES+1)

    def test_redirect_and_content_type(self):
        for status in (301, 307, 400, 429, 503, 200):
            self.reply.status = status
            self.reply.headers.get_content_type.return_value = "text/html" if status == 200 else "application/json"
            self.denied()
        self.assertEqual(self.http.request.call_count, 6)
        self.reply.read.assert_not_called()

    def test_no_retries_or_failure_leaks(self):
        self.http.request.side_effect = TimeoutError(KEY)
        with patch("sys.stdout", new_callable=io.StringIO) as out, patch("sys.stderr", new_callable=io.StringIO) as err:
            self.denied()
        self.assertEqual(out.getvalue() + err.getvalue(), "")
        self.http.request.assert_called_once()
        self.http.close.assert_called_once()
