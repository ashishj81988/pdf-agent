"""API tests with a scripted fake model: no key and no network.

    python3 -m unittest discover -s tests -v      (from the server/ folder)
"""
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["AGENT_SERVER_TOKEN"] = "test-token"
os.environ["GOOGLE_API_KEY"] = ""

from fastapi.testclient import TestClient  # noqa: E402

from app import config, deps, main  # noqa: E402
from app.llm import Reply, ToolCall  # noqa: E402

config.SERVER_TOKEN = "test-token"
config.TRACE_DIR = Path(os.environ.get("TMPDIR", "/tmp")) / "pdf_agent_test_traces"
config.USAGE_DB = config.TRACE_DIR.with_name("pdf_agent_test_usage.db")
AUTH = {"Authorization": "Bearer test-token"}
ALL_TOOLS = ["get_pdf_info", "split_pdf", "compress_pdf", "open_pdf"]


class FakeLlm:
    """Plays back scripted replies and records what the server put into the history."""

    def __init__(self, script):
        self.script = list(script)
        self.seen = []

    def user_text(self, text):
        return {"role": "user", "text": text}

    def tool_results(self, results):
        return {"role": "user", "results": results}

    async def next_reply(self, conversation):
        self.seen.append((list(conversation.history), [t["name"] for t in conversation.tools]))
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        text, calls = item
        return Reply(text=text, tool_calls=[ToolCall(n, a) for n, a in calls], content={"role": "model", "item": item})


class ApiTest(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(main.app)
        main.store._sessions.clear()

    def use(self, script):
        fake = FakeLlm(script)
        main.app.dependency_overrides[main.get_llm] = lambda: fake
        self.addCleanup(main.app.dependency_overrides.clear)
        return fake

    def start(self, tools=ALL_TOOLS):
        r = self.client.post("/v1/sessions", json={"client_tools": tools}, headers=AUTH)
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()["session_id"]

    def test_health_needs_no_token(self):
        self.assertTrue(self.client.get("/health").json()["ok"])

    def test_everything_else_needs_the_token(self):
        self.assertEqual(self.client.post("/v1/sessions", json={"client_tools": ALL_TOOLS}).status_code, 401)
        bad = {"Authorization": "Bearer nope"}
        self.assertEqual(self.client.post("/v1/sessions", json={"client_tools": ALL_TOOLS}, headers=bad).status_code, 401)

    def test_two_step_command(self):
        fake = self.use([
            (None, [("split_pdf", {"file": "input", "ranges": [{"from": 3, "to": 7}]})]),
            (None, [("compress_pdf", {"file": "out_1"})]),
            ("Ho gaya.", []),
        ])
        sid = self.start()
        r = self.client.post(f"/v1/sessions/{sid}/messages", json={"text": "page 3 se 7 nikalo phir compress karo"}, headers=AUTH).json()
        self.assertEqual([c["name"] for c in r["tool_calls"]], ["split_pdf"])
        self.assertIsNone(r["reply"])
        r = self.client.post(f"/v1/sessions/{sid}/tool-results", headers=AUTH,
                             json={"results": [{"name": "split_pdf", "payload": {"ok": True, "result": {"files": ["out_1"]}}}]}).json()
        self.assertEqual(r["tool_calls"][0], {"name": "compress_pdf", "args": {"file": "out_1"}})
        r = self.client.post(f"/v1/sessions/{sid}/tool-results", headers=AUTH,
                             json={"results": [{"name": "compress_pdf", "payload": {"ok": True, "result": {"file": "out_2"}}}]}).json()
        self.assertEqual(r, {"reply": "Ho gaya.", "tool_calls": []})
        # user, model, results, model, results -> five turns before the last model call
        self.assertEqual(len(fake.seen[-1][0]), 5)

    def test_only_tools_the_app_has_are_offered(self):
        fake = self.use([("ok", [])])
        sid = self.start(tools=["split_pdf", "tool_from_the_future"])
        self.client.post(f"/v1/sessions/{sid}/messages", json={"text": "hi"}, headers=AUTH)
        self.assertEqual(fake.seen[0][1], ["split_pdf"])

    def test_results_must_match_the_pending_calls(self):
        self.use([(None, [("split_pdf", {})])])
        sid = self.start()
        self.client.post(f"/v1/sessions/{sid}/messages", json={"text": "x"}, headers=AUTH)
        r = self.client.post(f"/v1/sessions/{sid}/tool-results", headers=AUTH,
                             json={"results": [{"name": "open_pdf", "payload": {}}]})
        self.assertEqual(r.status_code, 400)
        r = self.client.post(f"/v1/sessions/{sid}/messages", json={"text": "again"}, headers=AUTH)
        self.assertEqual(r.status_code, 409)

    def test_results_without_a_pending_call_are_refused(self):
        self.use([("hello", [])])
        sid = self.start()
        self.client.post(f"/v1/sessions/{sid}/messages", json={"text": "x"}, headers=AUTH)
        r = self.client.post(f"/v1/sessions/{sid}/tool-results", headers=AUTH, json={"results": [{"name": "split_pdf", "payload": {}}]})
        self.assertEqual(r.status_code, 409)

    def test_tool_call_limit_stops_a_looping_model(self):
        self.use([(None, [("get_pdf_info", {"file": "input"})])] * 20)
        sid = self.start()
        r = self.client.post(f"/v1/sessions/{sid}/messages", json={"text": "x"}, headers=AUTH).json()
        steps = 0
        while r["tool_calls"]:
            steps += 1
            r = self.client.post(f"/v1/sessions/{sid}/tool-results", headers=AUTH,
                                 json={"results": [{"name": "get_pdf_info", "payload": {"ok": True}}]}).json()
        self.assertEqual(steps, config.MAX_TOOL_CALLS)
        self.assertIn("Stopped", r["reply"])

    def test_a_failed_model_call_leaves_the_session_usable(self):
        fake = self.use([RuntimeError("overloaded"), ("ok now", [])])
        sid = self.start()
        r = self.client.post(f"/v1/sessions/{sid}/messages", json={"text": "x"}, headers=AUTH)
        self.assertEqual(r.status_code, 502)
        r = self.client.post(f"/v1/sessions/{sid}/messages", json={"text": "x"}, headers=AUTH)
        self.assertEqual(r.json()["reply"], "ok now")
        self.assertEqual(len(fake.seen[-1][0]), 1)  # the failed turn was removed

    def test_tool_results_can_be_resent_after_a_failed_model_call(self):
        self.use([(None, [("split_pdf", {})]), RuntimeError("overloaded"), ("done", [])])
        sid = self.start()
        self.client.post(f"/v1/sessions/{sid}/messages", json={"text": "x"}, headers=AUTH)
        body = {"results": [{"name": "split_pdf", "payload": {"ok": True}}]}
        self.assertEqual(self.client.post(f"/v1/sessions/{sid}/tool-results", json=body, headers=AUTH).status_code, 502)
        self.assertEqual(self.client.post(f"/v1/sessions/{sid}/tool-results", json=body, headers=AUTH).json()["reply"], "done")

    def test_unknown_session(self):
        self.use([])
        self.assertEqual(self.client.post("/v1/sessions/nope/messages", json={"text": "x"}, headers=AUTH).status_code, 404)

    def test_no_api_key_is_a_clear_503(self):
        sid = self.start()
        config.API_KEY = ""
        deps._llm = None
        r = self.client.post(f"/v1/sessions/{sid}/messages", json={"text": "x"}, headers=AUTH)
        self.assertEqual(r.status_code, 503)


if __name__ == "__main__":
    unittest.main()
