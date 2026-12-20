"""No network, environment credentials or model downloads in these tests."""
import json
import unittest
from unittest.mock import Mock, patch

import providers


EVENT = dict(symbol="005930", kind="news", title="합성 제목", occurred="2026-12-20T10:00:00+09:00",
             raw="private", memory="private", chat="private")
TEXT = json.dumps(dict(eligible=True, score=.2, reason="합성"))
KEY = "fake-test-value-never-issued"


class DesktopAdapters(unittest.TestCase):
    @staticmethod
    def wire(data, status=200):
        connection = Mock()
        response = connection.return_value.getresponse.return_value
        response.status = status
        response.read.return_value = json.dumps(data).encode()
        return connection

    def test_desktop_and_cli_versions_are_separate(self):
        old = providers.recipe("openai", 1, online=True)
        current = providers.desktop_recipe("openai")
        self.assertNotEqual(old["model"],current["model"])
        connection = Mock()
        with patch.object(providers, "os") as env:
            for spec in (current,dict(current,client="fake"),dict(current,model=old["model"])):
                with self.assertRaises(ValueError):
                    providers.fetch_once(spec,EVENT,send=True,connection=connection)
            env.environ.get.assert_not_called()
        connection.assert_not_called()

    def test_desktop_only_title_fields_usage_and_auth(self):
        for provider, expected in (("openai", .000165), ("anthropic", .00002)):
            spec = providers.desktop_recipe(provider)
            if provider == "openai":
                reply = dict(status="completed",output=[dict(type="message",role="assistant",
                             content=[dict(type="output_text", text=TEXT)])])
            else:
                reply = dict(stop_reason="end_turn",role="assistant",content=[dict(type="text", text=TEXT)])
            reply.update(model=spec["model"], usage=dict(input_tokens=100, output_tokens=20))
            meter = {}
            connection = self.wire(reply)
            self.assertEqual(providers.fetch_once(spec, EVENT, send=True, connection=connection,
                             credential=KEY, meter=meter),(TEXT,None))
            self.assertEqual(meter, dict(input_tokens=100, output_tokens=20, cost_usd=expected))
            method, path, content, headers = connection.return_value.request.call_args.args
            self.assertEqual((method,path),("POST",providers.HOSTS[provider][1]))
            self.assertNotIn("private",content.decode())
            self.assertNotIn(KEY,content.decode())
            self.assertEqual(headers["Authorization"], "Bearer " + KEY)
            self.assertNotIn("x-api-key", headers)

    def test_billing_metadata_optional_and_nonnegative(self):
        for invalid in (None,{},dict(input_tokens=1,output_tokens=-2),dict(input_tokens=1,output_tokens=True)):
            self.assertEqual(providers.usage("openai", invalid), {})

    def test_ollama_frozen_loopback_and_no_pull(self):
        conn = self.wire(dict(model=providers.OLLAMA,done=True,done_reason="stop",response=TEXT,
                              prompt_eval_count=10,eval_count=12))
        with self.assertRaises(ValueError):
            providers.ollama_once(EVENT,connection=conn)
        meter = {}
        self.assertEqual(providers.ollama_once(EVENT,send=True,connection=conn,meter=meter),(TEXT,None))
        conn.assert_called_once_with("127.0.0.1",11434,timeout=30)
        method,path,content,_ = conn.return_value.request.call_args.args
        self.assertEqual((method,path),("POST","/api/generate"))
        self.assertNotIn(b"private",content)
        self.assertFalse(json.loads(content)["stream"])
        self.assertEqual(meter,dict(input_tokens=10,output_tokens=12,cost_usd=0))

    def test_ollama_rejects_tool_calls_wrong_model_http_redirect_and_partial(self):
        data = dict(model=providers.OLLAMA,done=True,done_reason="stop",response=TEXT)
        for change in ({"model":"other"}, {"done":False}, {"done_reason":"length"},{"tool_calls":[{}]}):
            conn = self.wire(dict(data, **change))
            self.assertEqual(providers.ollama_once(EVENT,send=True,connection=conn),(None,"format"))
        conn = self.wire(data, status=302)
        self.assertEqual(providers.ollama_once(EVENT,send=True,connection=conn),(None,"provider"))
        self.assertEqual(conn.call_count,1)
