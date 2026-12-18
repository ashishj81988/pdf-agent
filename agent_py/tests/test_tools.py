"""Unit tests for the tools. No model and no API key: the tools are plain functions.

    python3 -m unittest discover -s tests -v      (from the agent_py/ folder)
"""
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
os.environ["PDF_AGENT_NO_OPEN"] = "1"  # tests must not pop a viewer open

import make_samples  # noqa: E402
from pdf_agent import tools  # noqa: E402
from pypdf import PdfReader  # noqa: E402


class FakeContext:
    """Stands in for ADK's ToolContext: the tools only use .state."""

    def __init__(self, files=None):
        self.state = {} if files is None else {"files": dict(files)}


class ToolsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        make_samples.main()
        cls.tmp = Path(tempfile.mkdtemp())
        tools.OUT_DIR = cls.tmp / "out"
        os.environ["PDF_AGENT_ROOT"] = str(HERE / "samples")
        cls.interview = str(HERE / "samples" / "Interview_questions_android.pdf")
        cls.resume = str(HERE / "samples" / "Resume_Rahul_Verma.pdf")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def ctx(self):
        return FakeContext({"input": self.interview, "input_2": self.resume})

    def pages(self, ctx, file_id):
        return len(PdfReader(ctx.state["files"][file_id]).pages)

    def test_every_tool_has_the_apps_description(self):
        for fn in tools.ALL:
            self.assertTrue(fn.__doc__.startswith(tools.SPECS[fn.__name__]["description"]), fn.__name__)

    def test_info(self):
        self.assertEqual(tools.get_pdf_info("input", tool_context=self.ctx())["result"]["pages"], 3)

    def test_split_then_use_the_new_id(self):
        ctx = self.ctx()
        out = tools.split_pdf("input", [{"from": 2, "to": 3}], tool_context=ctx)
        self.assertEqual(out["result"]["files"], ["out_1"])
        self.assertEqual(self.pages(ctx, "out_1"), 2)
        self.assertEqual(tools.get_pdf_info("out_1", tool_context=ctx)["result"]["pages"], 2)

    def test_split_rejects_a_page_that_does_not_exist(self):
        out = tools.split_pdf("input", [{"from": 3, "to": 9}], tool_context=self.ctx())
        self.assertFalse(out["ok"])
        self.assertIn("3 pages", out["error"])

    def test_unknown_file_id_lists_the_real_ones(self):
        out = tools.get_pdf_info("nope", tool_context=self.ctx())
        self.assertFalse(out["ok"])
        self.assertIn("input", out["error"])

    def test_merge(self):
        ctx = self.ctx()
        out = tools.merge_pdfs(["input", "input_2"], tool_context=ctx)
        self.assertEqual(self.pages(ctx, out["result"]["file"]), 5)

    def test_watermark_keeps_the_pages(self):
        ctx = self.ctx()
        out = tools.add_watermark("input", "DRAFT", tool_context=ctx)
        self.assertTrue(out["ok"], out)
        self.assertEqual(self.pages(ctx, out["result"]["file"]), 3)

    def test_lock_needs_a_configured_password_and_never_takes_one_from_the_model(self):
        os.environ.pop("PDF_AGENT_PASSWORD", None)
        self.assertFalse(tools.lock_pdf("input", tool_context=self.ctx())["ok"])
        self.assertEqual(set(tools.SPECS["lock_pdf"]["parameters"]["properties"]), {"file"})

    def test_lock_then_unlock(self):
        os.environ["PDF_AGENT_PASSWORD"] = "test-only"
        try:
            ctx = self.ctx()
            locked = tools.lock_pdf("input", tool_context=ctx)["result"]["file"]
            self.assertTrue(PdfReader(ctx.state["files"][locked]).is_encrypted)
            self.assertIn("password protected", tools.get_pdf_info(locked, tool_context=ctx)["error"])
            unlocked = tools.unlock_pdf(locked, tool_context=ctx)["result"]["file"]
            self.assertFalse(PdfReader(ctx.state["files"][unlocked]).is_encrypted)
        finally:
            os.environ.pop("PDF_AGENT_PASSWORD", None)

    def test_find_by_name(self):
        ctx = FakeContext()
        out = tools.find_pdfs("resume cv", tool_context=ctx)["result"]
        self.assertEqual([f["name"] for f in out["files"]], ["Resume_Rahul_Verma.pdf"])
        self.assertEqual(out["pdfs_on_device"], 3)
        self.assertEqual(out["files"][0]["file"], "pdf_1")

    def test_search_reports_pages_and_never_text(self):
        ctx = FakeContext()
        ids = [f["file"] for f in tools.find_pdfs("", tool_context=ctx)["result"]["files"]]
        out = tools.search_in_pdfs(ids, "Android  Developer", tool_context=ctx)["result"]
        found = {r["name"]: r for r in out["results"] if r["status"] == "found"}
        self.assertEqual(set(found), {"Resume_Rahul_Verma.pdf", "Interview_questions_android.pdf"})
        self.assertEqual(found["Resume_Rahul_Verma.pdf"]["pages"], [1])
        for r in out["results"]:
            self.assertTrue(set(r) <= {"file", "name", "status", "pages", "matches", "pages_searched", "pages_total", "detail"})

    def test_search_marks_a_locked_file_instead_of_saying_not_found(self):
        os.environ["PDF_AGENT_PASSWORD"] = "test-only"
        try:
            ctx = self.ctx()
            locked = tools.lock_pdf("input", tool_context=ctx)["result"]["file"]
            out = tools.search_in_pdfs([locked], "android", tool_context=ctx)["result"]
            self.assertEqual(out["results"][0]["status"], "locked")
        finally:
            os.environ.pop("PDF_AGENT_PASSWORD", None)

    def test_open_returns_the_name(self):
        out = tools.open_pdf("input", tool_context=self.ctx())
        self.assertEqual(out["result"]["name"], "Interview_questions_android.pdf")

    def test_images_is_an_honest_no(self):
        self.assertFalse(tools.pdf_to_images("input", tool_context=self.ctx())["ok"])


if __name__ == "__main__":
    unittest.main()
