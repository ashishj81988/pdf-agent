"""Keyword search and rank fusion. No key and no network.

    python3 -m unittest discover -s tests -v      (from the server/ folder)
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import rag, search  # noqa: E402

PASSAGES = [
    "Clause WH-4.1: Cold room. The cold room is kept between 2 and 8 degrees Celsius. Sensor TL-88 logs it.",
    "Clause WH-4.2: Frozen storage. Frozen goods are held at minus 18 degrees Celsius or colder.",
    "Clause WH-11.1: Forklift rules. The speed limit inside the building is 8 km per hour.",
    "Clause WH-12.3: Working at height. Work above two metres needs a harness.",
]


class TokenizeTest(unittest.TestCase):
    def test_codes_stay_whole_and_also_match_by_their_parts(self):
        tokens = search.tokenize("What does clause WH-12.3 say?")
        self.assertIn("wh-12.3", tokens)
        self.assertIn("12", tokens)
        self.assertNotIn("what", tokens)  # too common to tell passages apart

    def test_case_and_punctuation_do_not_matter(self):
        self.assertEqual(search.tokenize("Cold-room, COLD room!"), ["cold-room", "cold", "room", "cold", "room"])


class Bm25Test(unittest.TestCase):
    def setUp(self):
        self.index = search.Bm25(PASSAGES)

    def best(self, query):
        scores = self.index.scores(query)
        return scores.index(max(scores))

    def test_an_exact_code_finds_its_passage(self):
        self.assertEqual(self.best("clause WH-12.3"), 3)
        self.assertEqual(self.best("what is TL-88"), 0)

    def test_a_rare_word_outweighs_a_common_one(self):
        # "celsius" is in two passages, "frozen" in one: the frozen passage must win.
        self.assertEqual(self.best("frozen celsius"), 1)

    def test_no_shared_word_scores_nothing(self):
        self.assertEqual(set(self.index.scores("refrigerated area")), {0.0})
        self.assertEqual(search.ranking(self.index.scores("refrigerated area"), keep_zero=False), [])


class FusionTest(unittest.TestCase):
    def test_an_item_ranked_well_by_both_lists_wins(self):
        fused = search.reciprocal_rank_fusion([[0, 1, 2], [2, 1, 0]])
        self.assertEqual({i for i, _ in fused}, {0, 1, 2})
        fused = search.reciprocal_rank_fusion([[1, 0, 2], [1, 2, 0]])
        self.assertEqual(fused[0][0], 1)

    def test_an_item_only_one_list_knows_still_gets_in(self):
        fused = dict(search.reciprocal_rank_fusion([[0, 1], [5]]))
        self.assertIn(5, fused)
        self.assertGreater(fused[0], fused[1])


class DocumentSearchTest(unittest.TestCase):
    def setUp(self):
        chunks = [rag.Chunk(page=i + 1, text=t) for i, t in enumerate(PASSAGES)]
        # Made-up vectors: by "meaning", the question below is closest to the forklift passage.
        self.doc = rag.Document("d", "manual", 4, chunks, [[1, 0, 0], [0.9, 0.1, 0], [0, 1, 0], [0, 0, 1]])
        self.query_vector = [0.1, 0.99, 0]

    def pages(self, mode, text="clause WH-12.3"):
        return [h.chunk.page for h in self.doc.search(self.query_vector, 4, query_text=text, mode=mode)]

    def test_vector_mode_ignores_the_words(self):
        self.assertEqual(self.pages("vector")[0], 3)

    def test_bm25_mode_ignores_the_vector_and_returns_only_matches(self):
        self.assertEqual(self.pages("bm25")[0], 4)
        self.assertEqual(self.pages("bm25", "refrigerated area"), [])

    def test_rrf_lifts_the_keyword_match_that_vector_search_ranked_last(self):
        self.assertEqual(self.pages("vector")[-1], 4)
        fused = self.pages("rrf")
        self.assertIn(4, fused[:3])
        self.assertIn(3, fused[:3])  # and the best match by meaning is still near the top

    def test_hybrid_bonus_breaks_a_near_tie_but_cannot_overrule_a_clear_winner(self):
        chunks = [rag.Chunk(1, "Clause WH-4.1: the cold room"), rag.Chunk(2, "Clause WH-4.2: frozen storage"),
                  rag.Chunk(3, "Clause WH-9.9: something else entirely")]
        near_tie = rag.Document("d", "m", 3, chunks, [[1.0, 0.0], [0.999, 0.045], [0.0, 1.0]])
        find = lambda doc, q: [h.chunk.page for h in doc.search([1.0, 0.0], 3, query_text=q, mode="hybrid")]
        self.assertEqual(find(near_tie, "refrigerated area")[0], 1)   # no word matches: meaning decides
        self.assertEqual(find(near_tie, "WH-4.2")[0], 2)              # the exact code tips a near tie
        self.assertEqual(find(near_tie, "WH-9.9")[0], 1)              # but cannot beat a far better meaning match

    def test_hybrid_falls_back_to_meaning_when_no_word_matches(self):
        self.assertEqual(self.pages("hybrid", "refrigerated area"), self.pages("vector"))

    def test_without_question_text_the_search_is_by_vector(self):
        self.assertEqual([h.chunk.page for h in self.doc.search(self.query_vector, 2, mode="hybrid")],
                         self.pages("vector")[:2])


if __name__ == "__main__":
    unittest.main()
