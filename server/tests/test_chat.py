"""Standalone chat tests: a scripted fake model, but the real PDF tools on real PDF files.

    python3 -m unittest discover -s tests -v      (from the server/ folder)
"""
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["AGENT_SERVER_TOKEN"] = "test-token"
os.environ["GOOGLE_API_KEY"] = ""

from fastapi.testclient import TestClient  # noqa: E402
from pypdf import PdfReader  # noqa: E402

from app import chat, config, main, pdf_tools, rag  # noqa: E402
from app.llm import Reply, ToolCall  # noqa: E402

config.SERVER_TOKEN = "test-token"
config.TRACE_DIR = Path(tempfile.gettempdir()) / "pdf_agent_test_traces"
config.USAGE_DB = config.TRACE_DIR.with_name("pdf_agent_test_usage.db")
config.CHAT_DIR = Path(tempfile.mkdtemp(prefix="pdf_agent_chat_"))
AUTH = {"Authorization": "Bearer test-token"}
SAMPLES = Path(__file__).resolve().parents[1] / "samples"
HANDBOOK = (SAMPLES / "Employee_handbook_specimen.pdf").read_bytes()   # 10 pages
POLICY = (SAMPLES / "Health_policy_specimen.pdf").read_bytes()         # 8 pages


class FakeLlm:
    """Plays back scripted replies and keeps what the server sent, so tests can read the history."""

    def __init__(self, script):
        self.script, self.seen = list(script), []

    def user_text(self, text):
        return {"role": "user", "text": text}

    def tool_results(self, results):
        return {"role": "user", "results": results}

    async def next_reply(self, conversation):
        self.seen.append((list(conversation.history), [t["name"] for t in conversation.tools], conversation.system_prompt))
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        text, calls = item
        return Reply(text=text, tool_calls=[ToolCall(n, a) for n, a in calls], content={"role": "model", "item": item})


class WordEmbedder:
    def _vector(self, text):
        vector = [0.0] * 256
        for word in text.lower().split():
            word = "".join(c for c in word if c.isalnum())
            if len(word) > 3:
                vector[sum(ord(c) * (i + 1) for i, c in enumerate(word)) % 256] += 1.0
        return rag.normalize(vector)

    async def embed_documents(self, texts):
        self.embedded = getattr(self, "embedded", 0) + 1
        return [self._vector(t) for t in texts]

    async def embed_query(self, text):
        return self._vector(text)


class FakeAnswerer:
    async def answer(self, question, hits):
        return rag.Answer(text="18 days of earned leave.", found=True, pages=[hits[0].chunk.page])


class ChatTest(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(main.app)
        chat.chats.clear()
        self.embedder = WordEmbedder()
        main.app.dependency_overrides[main.get_embedder] = lambda: self.embedder
        main.app.dependency_overrides[main.get_answerer] = lambda: FakeAnswerer()
        self.addCleanup(main.app.dependency_overrides.clear)
        self.chat = self.client.post("/v1/chats", headers=AUTH).json()["chat_id"]

    def use(self, script):
        fake = FakeLlm(script)
        main.app.dependency_overrides[main.get_llm] = lambda: fake
        return fake

    def upload(self, data=HANDBOOK, name="handbook.pdf"):
        return self.client.post(f"/v1/chats/{self.chat}/files?name={name}", content=data,
                                headers={**AUTH, "Content-Type": "application/pdf"})

    def say(self, text, **extra):
        return self.client.post(f"/v1/chats/{self.chat}/messages", json={"text": text, **extra}, headers=AUTH)

    def pdf(self, file_id):
        r = self.client.get(f"/v1/chats/{self.chat}/files/{file_id}", headers=AUTH)
        self.assertEqual(r.status_code, 200, r.text)
        return PdfReader(io.BytesIO(r.content))

    # ------------------------------------------------------------ files

    def test_uploads_get_ids_and_the_model_is_told_about_them(self):
        self.assertEqual(self.upload().json()["id"], "input")
        self.assertEqual(self.upload(POLICY, "policy.pdf").json()["id"], "pdf_1")
        fake = self.use([("ok", [])])
        self.say("hello")
        first_message = fake.seen[0][0][0]["text"]
        self.assertEqual(first_message, "Workspace files: input (handbook.pdf), pdf_1 (policy.pdf)\n\n"
                                        "Reply in: English\nUser command: hello")

    def test_the_reply_language_is_set_per_message_not_by_the_first_one(self):
        self.upload()
        fake = self.use([("ok", [])] * 3)
        for text in ("page 2 se 4 nikalo kya?", "add watermark DRAFT", "पेज 2 निकालो"):
            self.say(text)
        sent = [turn["text"].split("\n")[2] for turn in fake.seen[-1][0] if turn.get("text")]
        self.assertEqual([line.split("(")[0].strip() for line in sent],
                         ["Reply in: Hinglish", "Reply in: English", "Reply in: Hindi in Devanagari script"])

    def test_not_a_pdf_is_refused(self):
        self.assertEqual(self.upload(b"hello", "notes.pdf").status_code, 422)

    def test_the_file_on_disk_is_named_by_its_id_not_by_the_upload(self):
        self.upload(name="../../evil.pdf")
        workspace = chat.chats.get(self.chat).workspace
        self.assertEqual(workspace.files["input"].name, "input.pdf")
        self.assertEqual(workspace.files["input"].parent, config.CHAT_DIR / self.chat)
        self.assertNotIn("/", workspace.names["input"])

    def test_needs_the_token(self):
        self.assertEqual(self.client.post("/v1/chats").status_code, 401)
        self.assertEqual(self.client.get(f"/v1/chats/{self.chat}/files/input").status_code, 401)
        self.assertEqual(self.client.post(f"/v1/chats/{self.chat}/messages", json={"text": "x"}).status_code, 401)

    def test_one_chat_cannot_read_another_chats_file(self):
        self.upload()
        other = self.client.post("/v1/chats", headers=AUTH).json()["chat_id"]
        self.assertEqual(self.client.get(f"/v1/chats/{other}/files/input", headers=AUTH).status_code, 404)

    def test_deleting_a_chat_deletes_its_files(self):
        self.upload()
        folder = config.CHAT_DIR / self.chat
        self.assertTrue(folder.exists())
        self.client.delete(f"/v1/chats/{self.chat}", headers=AUTH)
        self.assertFalse(folder.exists())
        self.use([])
        self.assertEqual(self.say("x").status_code, 404)

    # ------------------------------------------------------------ the tools really run

    def test_split_then_merge_makes_real_pdfs(self):
        self.upload()
        self.upload(POLICY, "policy.pdf")
        self.use([
            (None, [("split_pdf", {"file": "input", "ranges": [{"from": 3, "to": 5}]})]),
            (None, [("merge_pdfs", {"files": ["out_1", "pdf_1"]})]),
            ("Ho gaya.", []),
        ])
        r = self.say("handbook ke page 3 se 5 nikalo aur policy ke saath jodo").json()
        self.assertEqual(r["reply"], "Ho gaya.")
        self.assertEqual([(s["tool"], s["ok"]) for s in r["steps"]], [("split_pdf", True), ("merge_pdfs", True)])
        self.assertEqual(len(self.pdf("out_1").pages), 3)
        self.assertIn("18 days of earned leave", self.pdf("out_1").pages[0].extract_text())  # page 3 of the handbook
        self.assertEqual(len(self.pdf("out_2").pages), 3 + 8)
        self.assertEqual([f["id"] for f in r["files"]], ["input", "pdf_1", "out_1", "out_2"])
        self.assertEqual(r["files"][2], {"id": "out_1", "name": "handbook_pages_3-5.pdf", "size_kb": r["files"][2]["size_kb"], "kind": "result"})

    def test_a_tool_error_goes_back_to_the_model_as_text(self):
        self.upload()
        fake = self.use([
            (None, [("split_pdf", {"file": "input", "ranges": [{"from": 8, "to": 30}]})]),
            ("The PDF has only 10 pages.", []),
        ])
        r = self.say("page 8 se 30 nikalo").json()
        self.assertFalse(r["steps"][0]["ok"])
        self.assertIn("10 pages", r["steps"][0]["detail"])
        sent_back = fake.seen[1][0][-1]["results"][0][1]
        self.assertEqual(sent_back["ok"], False)
        self.assertEqual([f["id"] for f in r["files"]], ["input"])  # nothing was created

    def test_watermark_adds_the_text_to_every_page(self):
        self.upload(POLICY, "policy.pdf")
        self.use([(None, [("add_watermark", {"file": "input", "text": "DRAFT"})]), ("done", [])])
        self.say("add watermark DRAFT")
        marked = self.pdf("out_1")
        self.assertEqual(len(marked.pages), 8)
        self.assertTrue(all("DRAFT" in page.extract_text() for page in marked.pages))

    def test_watermark_on_some_pages_keeps_the_whole_document(self):
        self.upload(POLICY, "policy.pdf")
        self.use([(None, [("add_watermark", {"file": "input", "text": "DRAFT",
                                             "pages": [{"from": 4, "to": 5}]})]), ("done", [])])
        step = self.say("put DRAFT on pages 4 and 5, keep the rest").json()["steps"][0]
        marked = self.pdf("out_1")
        self.assertEqual(len(marked.pages), 8)  # nothing was cut out
        self.assertEqual([n for n, page in enumerate(marked.pages, 1) if "DRAFT" in page.extract_text()], [4, 5])
        self.assertIn("pages_stamped: [4, 5]", step["detail"])

    def test_watermark_page_outside_the_document_is_an_error(self):
        self.upload(POLICY, "policy.pdf")
        self.use([(None, [("add_watermark", {"file": "input", "text": "DRAFT",
                                             "pages": [{"from": 9, "to": 9}]})]), ("sorry", [])])
        step = self.say("x").json()["steps"][0]
        self.assertFalse(step["ok"])
        self.assertIn("The PDF has 8 pages", step["detail"])

    def test_find_pdfs_sorts_by_size_before_the_limit(self):
        self.upload(POLICY, "policy.pdf")
        self.upload(HANDBOOK, "handbook.pdf")
        workspace = chat.chats.get(self.chat).workspace
        sizes = {i: workspace.files[i].stat().st_size for i in workspace.files}
        biggest, smallest = max(sizes, key=sizes.get), min(sizes, key=sizes.get)
        largest = pdf_tools.find_pdfs(workspace, sort="largest", limit=1)
        self.assertEqual([f["file"] for f in largest["files"]], [biggest])
        self.assertEqual(largest["sorted_by"], "largest")
        self.assertEqual(pdf_tools.find_pdfs(workspace, sort="smallest", limit=1)["files"][0]["file"], smallest)
        with self.assertRaises(pdf_tools.ToolError):
            pdf_tools.find_pdfs(workspace, sort="oldest")

    def test_unknown_file_id_and_bad_arguments_are_errors_not_crashes(self):
        self.upload()
        self.use([(None, [("get_pdf_info", {"file": "out_9"}), ("split_pdf", {"file": "input"}),
                          ("make_coffee", {})]), ("sorry", [])])
        steps = self.say("x").json()["steps"]
        self.assertEqual([s["ok"] for s in steps], [False, False, False])
        self.assertIn("Available ids: input", steps[0]["detail"])
        self.assertIn("Bad arguments", steps[1]["detail"])
        self.assertIn("Unknown tool", steps[2]["detail"])

    def test_pdf_to_images_is_not_offered_and_ask_pdf_is(self):
        fake = self.use([("ok", [])])
        self.say("x")
        _history, tools, prompt = fake.seen[0]
        self.assertNotIn("pdf_to_images", tools)
        self.assertIn("ask_pdf", tools)
        self.assertEqual(len(tools), 11)
        self.assertIn("call ask_pdf", prompt)

    def test_open_pdf_is_reported_to_the_page(self):
        self.upload()
        self.use([(None, [("open_pdf", {"file": "input"})]), ("Opened.", [])])
        self.assertEqual(self.say("open it").json()["opened"], ["input"])
        self.use([("Nothing to do.", [])])
        self.assertEqual(self.say("thanks").json()["opened"], [])  # only this turn's opens

    # ------------------------------------------------------------ passwords

    def test_lock_without_a_password_tells_the_model_to_ask(self):
        self.upload()
        self.use([(None, [("lock_pdf", {"file": "input"})]), ("Type the password in the box.", [])])
        step = self.say("lock this pdf").json()["steps"][0]
        self.assertFalse(step["ok"])
        self.assertIn("password box", step["detail"])

    def test_lock_and_unlock_with_a_password_that_the_model_never_sees(self):
        self.upload()
        fake = self.use([(None, [("lock_pdf", {"file": "input"})]), ("Locked.", [])])
        r = self.say("lock this pdf", password="s3cret-pw").json()
        self.assertTrue(r["steps"][0]["ok"])
        locked = self.pdf("out_1")
        self.assertTrue(locked.is_encrypted)
        self.assertNotIn("s3cret-pw", json.dumps(fake.seen, default=str))      # not in anything sent to the model
        self.assertIsNone(chat.chats.get(self.chat).workspace.password)        # not kept after the request

        self.use([(None, [("unlock_pdf", {"file": "out_1"})]), ("Wrong password.", [])])
        self.assertIn("Wrong password", self.say("unlock it", password="nope").json()["steps"][0]["detail"])

        self.use([(None, [("unlock_pdf", {"file": "out_1"})]), ("Unlocked.", [])])
        r = self.say("unlock it", password="s3cret-pw").json()
        self.assertTrue(r["steps"][0]["ok"], r["steps"])
        self.assertFalse(self.pdf("out_2").is_encrypted)
        self.assertEqual(len(self.pdf("out_2").pages), 10)

    def test_the_trace_has_no_command_file_name_or_password(self):
        self.upload(name="my-salary-slip.pdf")
        self.use([(None, [("lock_pdf", {"file": "input"})]), ("Locked.", [])])
        self.say("lock my private salary slip", password="s3cret-pw")
        lines = "\n".join(f.read_text() for f in config.TRACE_DIR.glob("*.jsonl")).splitlines()
        mine = [line for line in lines if self.chat in line]
        self.assertGreaterEqual(len(mine), 3)  # two model calls and one tool
        joined = "\n".join(mine)
        for secret in ("s3cret-pw", "salary", "private"):
            self.assertNotIn(secret, joined)
        self.assertIn('"tool": "lock_pdf"', joined)

    # ------------------------------------------------------------ questions (RAG as a tool)

    def test_ask_pdf_answers_with_pages_and_embeds_the_pdf_only_once(self):
        self.upload()
        question = "How many days of earned leave and casual leave in a calendar year?"
        self.use([(None, [("ask_pdf", {"file": "input", "question": question})]),
                  ("You get 18 days of earned leave (page 3).", [])])
        r = self.say(question).json()
        self.assertTrue(r["steps"][0]["ok"], r["steps"])
        self.assertIn("pages [3]", r["steps"][0]["detail"])
        self.use([(None, [("ask_pdf", {"file": "input", "question": "notice period for managers?"})]), ("90 days.", [])])
        self.say("and the notice period?")
        self.assertEqual(self.embedder.embedded, 1)

    def test_ask_pdf_on_a_locked_pdf_is_an_error_the_model_can_read(self):
        self.upload()
        self.use([(None, [("lock_pdf", {"file": "input"})]), ("Locked.", [])])
        self.say("lock", password="pw123456")
        self.use([(None, [("ask_pdf", {"file": "out_1", "question": "leave?"})]), ("It is locked.", [])])
        step = self.say("how much leave?").json()["steps"][0]
        self.assertFalse(step["ok"])
        self.assertIn("locked", step["detail"].lower())

    # ------------------------------------------------------------ the loop

    def test_a_looping_model_is_stopped(self):
        self.upload()
        self.use([(None, [("get_pdf_info", {"file": "input"})])] * 30)
        r = self.say("x").json()
        self.assertEqual(len(r["steps"]), config.MAX_TOOL_CALLS)
        self.assertIn("Stopped", r["reply"])

    def test_a_failed_model_call_leaves_the_chat_usable(self):
        self.upload()
        fake = self.use([RuntimeError("overloaded"), ("ok now", [])])
        self.assertEqual(self.say("first").status_code, 502)
        self.assertEqual(self.say("second").json()["reply"], "ok now")
        self.assertEqual(len(fake.seen[1][0]), 1)  # the failed turn is not in the history

    def test_the_conversation_remembers_earlier_turns(self):
        self.upload()
        fake = self.use([(None, [("split_pdf", {"file": "input", "ranges": [{"from": 1, "to": 2}]})]), ("Done.", []),
                         (None, [("compress_pdf", {"file": "out_1"})]), ("Already small.", [])])
        self.say("first two pages nikalo")
        self.say("ab usko compress karo")
        last_history = fake.seen[-1][0]
        self.assertEqual(len(last_history), 7)  # user, model, results, model | user, model, results
        self.assertIn("out_1 (handbook_pages_1-2.pdf)", last_history[4]["text"])

    def test_the_web_page_is_served_and_holds_no_token(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("PDF Agent", r.text)
        self.assertNotIn("test-token", r.text)
        self.assertNotIn("innerHTML", r.text, "the page must insert replies and file names as text, not as HTML")


if __name__ == "__main__":
    unittest.main()
