"""Tests for BM25 keyword scoring and Reciprocal Rank Fusion."""

from keyword_search import BM25Index, KeywordSearch, reciprocal_rank_fusion, tokenize


def test_tokenize_lowercases_and_keeps_diacritics() -> None:
    assert tokenize("Distribuție: Carey Mulligan, 2013!") == [
        "distribuție", "carey", "mulligan", "2013"
    ]


def test_tokenize_drops_glue_words_in_english_and_romanian() -> None:
    assert tokenize("Who played Nick in the film?") == ["played", "nick", "film"]
    assert tokenize("Cine a jucat în filmul din 2013?") == ["jucat", "filmul", "2013"]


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


def test_words_are_rare_or_common_inside_their_own_source() -> None:
    texts = ["Nick Carraway rents a house."] * 5 + [  # the novel: Nick everywhere
        "Tobey Maguire as Nick Carraway.",  # position 5: the answer
        "Awards 2013.",  # position 6
        "Premiere 2013, New York.",  # position 7
    ]
    sources = ["novel.epub"] * 5 + ["film.html"] * 3
    query = "Nick Carraway 2013"

    shared = BM25Index(texts).scores(query)  # one index for everything
    film_ranking = KeywordSearch(texts, sources).rankings(query)[1]

    assert shared[6] > shared[5]  # shared: the novel makes "Nick" look common
    assert film_ranking[0] == 5  # per source: on the film page, "Nick" is rare


def test_rrf_prefers_an_index_found_by_both_rankings() -> None:
    by_meaning = [0, 1, 2]
    by_words = [1, 3]
    fused = reciprocal_rank_fusion([by_meaning, by_words])
    assert fused[0] == 1  # second by meaning, first by words: top of both lists wins
    assert sorted(fused) == [0, 1, 2, 3]  # nothing is lost