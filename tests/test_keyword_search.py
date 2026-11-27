"""Tests for BM25 keyword scoring and Reciprocal Rank Fusion."""

from keyword_search import BM25Index, reciprocal_rank_fusion, tokenize


def test_tokenize_lowercases_and_keeps_diacritics() -> None:
    assert tokenize("Distribuție: Carey Mulligan, 2013!") == [
        "distribuție", "carey", "mulligan", "2013"
    ]


def test_bm25_rare_word_beats_a_common_word_repeated() -> None:
    index = BM25Index([
        "Daisy, Daisy, Daisy Buchanan.",
        "Carey Mulligan plays the part.",
        "Daisy and Gatsby.",
    ])
    scores = index.scores("Daisy Mulligan")  # "daisy" is in 2 texts, "mulligan" only in 1
    assert scores.index(max(scores)) == 1  # one rare word is worth more than three common ones


def test_bm25_gives_zero_when_no_query_word_matches() -> None:
    index = BM25Index(["Refunds take 30 days."])
    assert index.scores("shipping costs") == [0.0]


def test_rrf_prefers_an_index_found_by_both_rankings() -> None:
    by_meaning = [0, 1, 2]
    by_words = [1, 3]
    fused = reciprocal_rank_fusion([by_meaning, by_words])
    assert fused[0] == 1  # second by meaning, first by words: top of both lists wins
    assert sorted(fused) == [0, 1, 2, 3]  # nothing is lost