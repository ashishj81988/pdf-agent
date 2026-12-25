"""RAG tests with a fake embedder and a fake answerer: no key and no network.

    python3 -m unittest discover -s tests -v      (from the server/ folder)
"""
import os
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["AGENT_SERVER_TOKEN"] = "test-token"
os.environ["GOOGLE_API_KEY"] = ""

from fastapi.testclient import TestClient  # noqa: E402

from app import config, main, rag  # noqa: E402

config.SERVER_TOKEN = "test-token"
config.TRACE_DIR = Path(os.environ.get("TMPDIR", "/tmp")) / "pdf_agent_test_traces"
config.USAGE_DB = config.TRACE_DIR.with_name("pdf_agent_test_usage.db")
AUTH = {"Authorization": "Bearer test-token"}
SAMPLES = Path(__file__).resolve().parents[1] / "samples"
HANDBOOK = (SAMPLES / "Employee_handbook_specimen.pdf").read_bytes()


class WordEmbedder:
    """Counts words into 256 buckets. Texts that share words get similar vectors,
    which is enough to test the plumbing. It knows nothing about meaning."""

    def _vector(self, text):
        vector = [0.0] * 256
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            if len(word) > 3:
                vector[sum(ord(c) * (i + 1) for i, c in enumerate(word)) % 256] += 1.0
        return rag.normalize(vector)

    async def embed_documents(self, texts):
        return [self._vector(t) for t in texts]

    async def embed_query(self, text):
        return self._vector(text)


class FakeAnswerer:
    def __init__(self, raw=None, error=None):
        self.raw, self.error, self.seen = raw, error, []

    async def answer(self, question, hits):
        self.seen.append((question, hits))
        if self.error:
            raise self.error
        return rag.parse_answer(self.raw or '{"answer": "ok", "found": true, "pages": [%d]}' % hits[0].chunk.page, hits)


class ChunkTest(unittest.TestCase):
    def test_chunks_keep_their_page_number_and_never_cross_a_page(self):
        chunks = rag.chunk_pages(["alpha " * 50, "", "beta " * 50], size=120, overlap=20)
        self.assertEqual({c.page for c in chunks}, {1, 3})  # the empty page makes no chunk
        self.assertTrue(all("beta" not in c.text for c in chunks if c.page == 1))

    def test_chunks_respect_the_size_and_do_not_cut_words(self):
        text = "The notice period is sixty days. " * 40
        chunks = rag.chunk_pages([text], size=200, overlap=40)
        self.assertGreater(len(chunks), 3)
        for c in chunks:
            self.assertLessEqual(len(c.text), 200)
            self.assertTrue(c.text.endswith(".") or c.text.endswith("days"), c.text[-20:])

    def test_overlap_repeats_the_end_of_one_chunk_at_the_start_of_the_next(self):
        words = " ".join(f"w{i}" for i in range(300))
        chunks = rag.chunk_pages([words], size=200, overlap=50)
        self.assertIn(chunks[0].text.split()[-1], chunks[1].text.split())

    def test_every_word_of_the_page_lands_in_some_chunk(self):
        words = [f"w{i}" for i in range(500)]
        chunks = rag.chunk_pages([" ".join(words)], size=150, overlap=30)
        self.assertEqual(set(words), {w for c in chunks for w in c.text.split()})

    def test_a_short_page_is_one_chunk(self):
        self.assertEqual([c.text for c in rag.chunk_pages(["hello world"])], ["hello world"])


class ParseAnswerTest(unittest.TestCase):
    HITS = [rag.Hit(rag.Chunk(3, "a"), 0.9), rag.Hit(rag.Chunk(5, "b"), 0.5)]

    def test_pages_the_model_was_not_shown_are_dropped(self):
        answer = rag.parse_answer('{"answer": "18 days", "found": true, "pages": [5, 3, 3, 42]}', self.HITS)
        self.assertEqual(answer.pages, [3, 5])

    def test_not_found_has_no_pages(self):
        answer = rag.parse_answer('{"answer": "Not in the document.", "found": false, "pages": [3]}', self.HITS)
        self.assertEqual((answer.found, answer.pages), (False, []))

    def test_bad_json_is_an_error_not_an_answer(self):
        with self.assertRaises(ValueError):
            rag.parse_answer("The answer is 18 days.", self.HITS)


class ExtractTest(unittest.TestCase):
    def test_sample_has_text_on_every_page(self):
        pages = rag.extract_pages(HANDBOOK)
        self.assertEqual(len(pages), 10)
        self.assertIn("18 days of earned leave", pages[2])

    def test_not_a_pdf(self):
        with self.assertRaises(rag.RagError) as caught:
            rag.extract_pages(b"this is not a pdf")
        self.assertEqual(caught.exception.status, 422)


class ApiTest(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(main.app)
        main.documents._documents.clear()
        self.answerer = FakeAnswerer()
        main.app.dependency_overrides[main.get_embedder] = lambda: WordEmbedder()
        main.app.dependency_overrides[main.get_answerer] = lambda: self.answerer
        self.addCleanup(main.app.dependency_overrides.clear)

    def upload(self, data=HANDBOOK, **kwargs):
        return self.client.post("/v1/documents?name=handbook.pdf", content=data,
                                headers={**AUTH, "Content-Type": "application/pdf"}, **kwargs)

    def test_upload_then_ask(self):
        r = self.upload()
        self.assertEqual(r.status_code, 200, r.text)
        info = r.json()
        self.assertEqual((info["name"], info["pages"], info["pages_without_text"]), ("handbook.pdf", 10, 0))
        self.assertGreaterEqual(info["chunks"], 10)

        r = self.client.post(f"/v1/documents/{info['document_id']}/questions", headers=AUTH,
                             json={"question": "How many days of earned leave and casual leave in a calendar year?", "top_k": 3})
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertEqual(len(body["sources"]), 3)
        self.assertEqual(body["sources"][0]["page"], 3)  # the leave page is the closest passage
        self.assertEqual(body["pages"], [3])
        self.assertEqual([s["used"] for s in body["sources"]], [s["page"] == 3 for s in body["sources"]])
        scores = [s["score"] for s in body["sources"]]
        self.assertEqual(scores, sorted(scores, reverse=True))
        # The answerer got the question and only the retrieved passages.
        question, hits = self.answerer.seen[0]
        self.assertIn("earned leave", question)
        self.assertEqual(len(hits), 3)

    def test_needs_the_token(self):
        self.assertEqual(self.client.post("/v1/documents", content=HANDBOOK).status_code, 401)
        self.assertEqual(self.client.post("/v1/documents/x/questions", json={"question": "q"}).status_code, 401)

    def test_not_a_pdf_is_a_422(self):
        self.assertEqual(self.upload(data=b"hello").status_code, 422)

    def test_too_large_is_a_413(self):
        old, config.RAG_MAX_BYTES = config.RAG_MAX_BYTES, 1000
        self.addCleanup(setattr, config, "RAG_MAX_BYTES", old)
        self.assertEqual(self.upload().status_code, 413)

    def test_unknown_document(self):
        r = self.client.post("/v1/documents/nope/questions", headers=AUTH, json={"question": "q"})
        self.assertEqual(r.status_code, 404)

    def test_a_failed_model_call_is_a_502_and_the_document_stays(self):
        doc = self.upload().json()["document_id"]
        self.answerer.error = RuntimeError("overloaded")
        r = self.client.post(f"/v1/documents/{doc}/questions", headers=AUTH, json={"question": "q"})
        self.assertEqual(r.status_code, 502)
        self.answerer.error = None
        r = self.client.post(f"/v1/documents/{doc}/questions", headers=AUTH, json={"question": "notice period"})
        self.assertEqual(r.status_code, 200)

    def test_delete_forgets_the_document(self):
        doc = self.upload().json()["document_id"]
        self.assertEqual(self.client.delete(f"/v1/documents/{doc}", headers=AUTH).status_code, 200)
        r = self.client.post(f"/v1/documents/{doc}/questions", headers=AUTH, json={"question": "q"})
        self.assertEqual(r.status_code, 404)

    def test_the_trace_has_numbers_but_no_text(self):
        import json
        doc = self.upload().json()["document_id"]
        self.client.post(f"/v1/documents/{doc}/questions", headers=AUTH, json={"question": "secret question about leave"})
        files = sorted(config.TRACE_DIR.glob("*.jsonl"))
        last = json.loads(files[-1].read_text().splitlines()[-1])
        self.assertEqual(last["step"], "question")
        self.assertIn("retrieved", last)
        self.assertNotIn("secret question", json.dumps(last))

    def test_prompt_keeps_passages_and_question_apart(self):
        hits = [rag.Hit(rag.Chunk(7, "Passwords must be 14 characters."), 0.8)]
        prompt = rag.build_question_prompt("How long is a password?", hits)
        self.assertIn("[Page 7]\nPasswords", prompt)
        self.assertNotIn("Passage 1", prompt)  # one number per passage: the page
        self.assertTrue(prompt.rstrip().endswith("Question: How long is a password?"))


class LanguageTest(unittest.TestCase):
    def test_the_answer_language_follows_the_question(self):
        cases = {
            "What is the notice period for a manager?": "English",
            "How many earned leave days do I get in a year?": "English",
            "salary har mahine kab aati hai?": "Hinglish",
            "full and final settlement kitne din me milta hai?": "Hinglish",
            "notice period kitna hai": "Hinglish",
            "page 2 se 4 nikalo": "Hinglish",
            "compress karo": "Hinglish",
            "merge kar do dono": "Hinglish",
            "pdf ko imge me bdlo": "Hinglish",
            "add watermark DRAFT": "English",
            "lock this pdf": "English",
            "Please do it for pages 2 to 4": "English",
            "सालाना लर्निंग बजट कितना है?": "Devanagari",
            "PDF में notice period कितना है?": "Devanagari",
        }
        for question, expected in cases.items():
            self.assertIn(expected, rag.answer_language(question), question)

    def test_the_prompt_names_the_language(self):
        prompt = rag.build_question_prompt("premium kitna hai?", [rag.Hit(rag.Chunk(1, "Premium: 18,400"), 0.7)])
        self.assertIn("Answer in: Hinglish", prompt)


if __name__ == "__main__":
    unittest.main()
