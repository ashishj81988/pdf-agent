"""Usage per user, the daily limit and the cost, with a fake model: no key and no network."""
import os
import sys
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["AGENT_SERVER_TOKEN"] = "test-token"
os.environ["GOOGLE_API_KEY"] = ""

from fastapi.testclient import TestClient  # noqa: E402

from app import config, main, usage  # noqa: E402
from app.llm import Reply, ToolCall  # noqa: E402

config.SERVER_TOKEN = "test-token"
config.TRACE_DIR = Path(tempfile.gettempdir()) / "pdf_agent_test_traces"


class FixedCostLlm:
    """Every call costs 1000 tokens in and 10 out. Asks for one tool, then answers."""

    def user_text(self, text):
        return "user"

    def tool_results(self, results):
        return "results"

    async def next_reply(self, conversation):
        calls = [ToolCall("get_pdf_info", {"file": "input"})] if conversation.history[-1] == "user" else []
        return Reply(text=None if calls else "Done.", tool_calls=calls, content="model",
                     tokens_in=1000, tokens_cached=400, tokens_out=10)


class UsageTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        for name, value in {"USAGE_DB": Path(folder.name) / "usage.db", "USER_DAILY_TOKENS": 3000}.items():
            patch = mock.patch.object(config, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        main.app.dependency_overrides[main.get_llm] = FixedCostLlm
        self.addCleanup(main.app.dependency_overrides.clear)
        self.client = TestClient(main.app)

    def headers(self, user):
        return {"Authorization": "Bearer test-token", **({"X-User-Id": user} if user else {})}

    def session(self, user):
        r = self.client.post("/v1/sessions", json={"client_tools": ["get_pdf_info"]}, headers=self.headers(user))
        self.assertEqual(r.status_code, 200, r.text)
        return "/v1/sessions/" + r.json()["session_id"]

    def message(self, session, user):
        return self.client.post(session + "/messages", json={"text": "kitne page hain"}, headers=self.headers(user))

    def tool_result(self, session, user):
        body = {"results": [{"name": "get_pdf_info", "payload": {"ok": True, "result": {"pages": 4}}}]}
        return self.client.post(session + "/tool-results", json=body, headers=self.headers(user))

    def rows(self):
        return self.client.get("/v1/usage", headers=self.headers("")).json()["rows"]

    def test_each_user_has_their_own_row(self):
        for user in ("android-demo", "ios-demo", "ios-demo"):
            s = self.session(user)
            self.message(s, user)
        rows = {r["user_id"]: r for r in self.rows()}
        self.assertEqual(rows["android-demo"]["calls"], 1)
        self.assertEqual(rows["ios-demo"]["calls"], 2)
        self.assertEqual((rows["ios-demo"]["tokens_in"], rows["ios-demo"]["tokens_cached"], rows["ios-demo"]["tokens_out"]),
                         (2000, 800, 20))

    def test_limit_stops_one_user_and_not_the_other(self):
        s = self.session("a")
        for _ in range(2):
            self.message(s, "a")
            self.tool_result(s, "a")  # 4 calls, 4040 tokens: over 3000
        refused = self.message(s, "a")
        self.assertEqual(refused.status_code, 429)
        self.assertIn("Daily limit", refused.json()["detail"])
        self.assertEqual(self.message(self.session("b"), "b").status_code, 200)

    def test_a_command_that_has_started_may_finish(self):
        usage.record("a", 2500, 0)
        s = self.session("a")
        self.assertEqual(self.message(s, "a").status_code, 200)  # now 3510: over the limit
        self.assertEqual(self.tool_result(s, "a").json()["reply"], "Done.")
        self.assertEqual(self.message(s, "a").status_code, 429)

    def test_yesterday_does_not_count_today(self):
        with mock.patch.object(usage, "date", wraps=date) as fake:
            fake.today.return_value = date.today() - timedelta(days=1)
            usage.record("a", 5000, 0)
        self.assertEqual(usage.tokens_today("a"), 0)
        self.assertEqual(len(self.rows()), 1)

    def test_the_session_pays_whoever_sends_the_next_request(self):
        s = self.session("a")
        self.message(s, "someone-else")
        self.assertEqual([r["user_id"] for r in self.rows()], ["a"])

    def test_no_id_is_one_shared_user_and_a_bad_id_is_refused(self):
        self.message(self.session(""), "")
        self.assertEqual(self.rows()[0]["user_id"], "unknown")
        r = self.client.post("/v1/sessions", json={"client_tools": ["get_pdf_info"]}, headers=self.headers("a b<script>"))
        self.assertEqual(r.status_code, 400)

    def test_cost(self):
        with mock.patch.multiple(config, PRICE_IN=0.30, PRICE_CACHED=0.03, PRICE_OUT=2.50):
            self.assertAlmostEqual(usage.cost_usd(1_000_000, 0, 0), 0.30)
            self.assertAlmostEqual(usage.cost_usd(1_000_000, 1_000_000, 0), 0.03)
            self.assertAlmostEqual(usage.cost_usd(0, 0, 1_000_000), 2.50)

    def test_usage_needs_the_token(self):
        self.assertEqual(self.client.get("/v1/usage").status_code, 401)
        self.assertEqual(self.client.get("/usage").status_code, 200)  # the page itself holds no data


if __name__ == "__main__":
    unittest.main()
