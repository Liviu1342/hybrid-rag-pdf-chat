"""Keyword search: BM25 scoring and Reciprocal Rank Fusion, no extra libraries."""

import math
import re
from collections import Counter

K1 = 1.5  # how quickly repeating a word stops raising the score
B = 0.75  # how much longer chunks are penalized (0 = not at all, 1 = fully)
RRF_K = 60  # standard constant: keeps the first place from dominating the fusion
WORD_PATTERN = re.compile(r"\w+")  # letters, digits and _, in any language (ă, ș, é...)
# Small "glue" words in English and Romanian: they say nothing about the topic, and in a
# page written in the other language they look rare, so BM25 would overvalue them
STOP_WORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does", "for", "from",
        "has", "have", "how", "in", "is", "it", "of", "on", "or", "that", "the", "this", "to",
        "was", "were", "what", "when", "where", "which", "who", "whom", "why", "with",
        "al", "ale", "ca", "care", "ce", "cine", "cu", "cum", "de", "din", "este", "în", "la",
        "lui", "o", "pe", "pentru", "sau", "se", "și", "un", "una", "unde", "când",
    }
)


def tokenize(text: str) -> list[str]:
    """Split text into lowercase topic words: "Who played Nick?" -> ["played", "nick"]."""
    return [word for word in WORD_PATTERN.findall(text.lower()) if word not in STOP_WORDS]


class BM25Index:
    """Scores texts by the query words they contain, rare words counting the most."""

    def __init__(self, texts: list[str]) -> None:
        self._counts = [Counter(tokenize(text)) for text in texts]  # word -> times, per text
        self._lengths = [sum(counts.values()) for counts in self._counts]
        self._average_length = max(sum(self._lengths) / max(len(texts), 1), 1.0)
        # In how many texts each word appears: rare words get a high IDF
        appears_in = Counter(word for counts in self._counts for word in counts)
        total = len(texts)
        self._idf = {
            word: math.log(1 + (total - n + 0.5) / (n + 0.5)) for word, n in appears_in.items()
        }

    def scores(self, query: str) -> list[float]:
        """One score per text, in the original order; 0 means no query word in it."""
        words = set(tokenize(query))  # a word repeated in the question counts once
        results: list[float] = []
        for counts, length in zip(self._counts, self._lengths):
            length_penalty = K1 * (1 - B + B * length / self._average_length)
            score = 0.0
            for word in words:
                times = counts.get(word, 0)
                if times > 0:
                    score += self._idf[word] * times * (K1 + 1) / (times + length_penalty)
            results.append(score)
        return results

class KeywordSearch:
    """One BM25 index per source: a word is rare or common inside its OWN source.

    With one shared index, "Nick" would look common on a film page only because
    the novel next to it says "Nick" hundreds of times.
    """

    def __init__(self, texts: list[str], sources: list[str]) -> None:
        positions: dict[str, list[int]] = {}  # source -> positions of its texts
        for position, source in enumerate(sources):
            positions.setdefault(source, []).append(position)
        self._groups = [
            (group, BM25Index([texts[i] for i in group])) for group in positions.values()
        ]

    def rankings(self, query: str) -> list[list[int]]:
        """One best-first list of matching positions for every source with a match."""
        result: list[list[int]] = []
        for group, index in self._groups:
            scores = index.scores(query)  # scores[j] belongs to group[j]
            matches = sorted(
                (j for j, score in enumerate(scores) if score > 0),  # only real matches
                key=lambda j: scores[j],
                reverse=True,
            )
            if matches:
                result.append([group[j] for j in matches])
        return result
    

def reciprocal_rank_fusion(rankings: list[list[int]]) -> list[int]:
    """Merge several best-first lists of indexes into one, using only the positions.

    Each list gives an index 1 / (RRF_K + position); the sums decide the new order,
    so an index near the top of several lists beats one that tops only a single list.
    """
    fused: dict[int, float] = {}
    for ranking in rankings:
        for position, index in enumerate(ranking, start=1):
            fused[index] = fused.get(index, 0.0) + 1 / (RRF_K + position)
    return sorted(fused, key=lambda index: fused[index], reverse=True)