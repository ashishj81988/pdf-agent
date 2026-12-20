"""Keyword search (BM25) and a way to combine it with vector search.

Vector search finds passages that mean the same as the question even when no word
matches ("refrigerated area" finds "cold room"). It is weak on exact tokens it has no
feeling for: a clause number, a form code, a sensor id. Keyword search is the opposite.
Hybrid search uses both. How they are combined matters more than expected: see
Document.search in rag.py and evals/README.md for what was measured.
"""
import math
import re
from collections import Counter

_TOKEN = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")  # keeps "wh-12.3", "grn-4" and "b-07-12-3" whole
# Words too common to tell one passage from another.
_STOP = frozenset("a an and are as at be by for from has have how in is it its may must no not of on or that the this "
                  "to was what when where which who will with do does did can i my me if".split())


def tokenize(text: str) -> list[str]:
    tokens = []
    for token in _TOKEN.findall(text.lower()):
        if token in _STOP:
            continue
        tokens.append(token)
        if "-" in token or "." in token:  # "wh-12.3" should also match a question that says "12.3"
            tokens += [part for part in re.split(r"[-.]", token) if part and part not in _STOP]
    return tokens


class Bm25:
    """Okapi BM25: a word counts for more when it is rare in the document and frequent in the passage,
    and a long passage does not win just by being long."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.counts = [Counter(tokenize(t)) for t in texts]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.average = (sum(self.lengths) / len(self.lengths)) if texts else 0.0
        containing = Counter(word for c in self.counts for word in c)
        n = len(texts)
        self.idf = {word: math.log(1 + (n - df + 0.5) / (df + 0.5)) for word, df in containing.items()}

    def scores(self, query: str) -> list[float]:
        words = [w for w in tokenize(query) if w in self.idf]
        out = []
        for counts, length in zip(self.counts, self.lengths):
            norm = self.k1 * (1 - self.b + self.b * length / self.average) if self.average else 0.0
            out.append(sum(self.idf[w] * counts[w] * (self.k1 + 1) / (counts[w] + norm) for w in words if counts[w]))
        return out


def ranking(scores: list[float], keep_zero: bool = True) -> list[int]:
    """Indexes from best to worst. With keep_zero False, items that scored nothing are left out."""
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return order if keep_zero else [i for i in order if scores[i] > 0]


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Merge rankings by position, not by score: vector and BM25 scores are on different scales
    and cannot be added. An item gets 1/(k + rank) from every list it appears in."""
    fused: dict[int, float] = {}
    for order in rankings:
        for position, index in enumerate(order, start=1):
            fused[index] = fused.get(index, 0.0) + 1.0 / (k + position)
    return sorted(fused.items(), key=lambda item: item[1], reverse=True)
