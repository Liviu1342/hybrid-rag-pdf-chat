"""Tests for the in-memory vector store, using a fake embedder instead of Ollama."""

from pathlib import Path

import pytest

import vector_store
from conftest import FakeEmbedder
from documents import Chunk
from vector_store import VectorStore, VectorStoreError, load_or_build_index


def test_search_returns_the_most_similar_chunk_first(store: VectorStore) -> None:
    results = store.search("How do I get a refund?", k=1)
    chunk, score = results[0]
    assert chunk.location == "page 3"
    assert score > 0.9


def test_search_returns_at_most_k_results(store: VectorStore) -> None:
    assert len(store.search("shipping", k=2)) == 2


def test_search_on_empty_store_returns_nothing() -> None:
    assert VectorStore(FakeEmbedder()).search("anything") == []


def test_adding_no_chunks_keeps_the_store_empty() -> None:
    empty = VectorStore(FakeEmbedder())
    empty.add([])
    assert len(empty) == 0


def test_saved_index_can_be_loaded_back(store: VectorStore, tmp_path: Path) -> None:
    store.save(tmp_path)
    loaded = VectorStore.load(tmp_path, FakeEmbedder())
    assert len(loaded) == 3
    assert loaded.search("shipping", k=1)[0][0].location == "page 7"


def test_loading_with_another_model_is_refused(store: VectorStore, tmp_path: Path) -> None:
    store.save(tmp_path)

    class OtherEmbedder(FakeEmbedder):
        model_name = "other-model"

    with pytest.raises(VectorStoreError, match="Re-index"):
        VectorStore.load(tmp_path, OtherEmbedder())


def test_combined_store_searches_every_source(store: VectorStore) -> None:
    other = VectorStore(FakeEmbedder())
    other.add([Chunk(text="Refunds for shipping costs.", location="slide 2", source="deck.pptx")])
    combined = VectorStore.combine([store, other])

    assert len(combined) == 4
    best, _score = combined.search("refunds for shipping", k=1)[0]  # only the deck has both words
    assert (best.source, best.location) == ("deck.pptx", "slide 2")


def test_combining_stores_from_different_models_is_refused(store: VectorStore) -> None:
    class OtherEmbedder(FakeEmbedder):
        model_name = "other-model"

    with pytest.raises(VectorStoreError, match="same embedding model"):
        VectorStore.combine([store, VectorStore(OtherEmbedder())])


def test_search_reserves_places_for_every_source(store: VectorStore) -> None:
    other = VectorStore(FakeEmbedder())
    other.add([Chunk(text="Shipping news.", location="slide 1", source="deck.pptx")])
    combined = VectorStore.combine([store, other])

    without = [chunk.source for chunk, _ in combined.search("refund", k=2)]
    with_reserve = [chunk.source for chunk, _ in combined.search("refund", k=2, per_source=1)]

    assert without == ["shop.pdf", "shop.pdf"]  # the big source takes every place
    assert sorted(with_reserve) == ["deck.pptx", "shop.pdf"]  # each source gets one


def test_changing_the_embedding_model_builds_a_new_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(vector_store, "INDEX_ROOT", tmp_path / "index")
    notes = tmp_path / "notes.txt"
    notes.write_text("Refunds take 30 days.", encoding="utf-8")

    class OtherEmbedder(FakeEmbedder):
        model_name = "other-model"

    load_or_build_index(notes, FakeEmbedder())
    load_or_build_index(notes, OtherEmbedder())  # used to raise VectorStoreError

    assert len(list((tmp_path / "index").iterdir())) == 2  # one index per model


def test_hybrid_search_finds_exact_words_the_embedder_misses() -> None:
    store = VectorStore(FakeEmbedder())
    store.add(
        [
            Chunk(text="Refunds: refunds take 30 days.", location="page 1", source="shop.pdf"),
            Chunk(text="Order 4711: refund of shipping costs.", location="page 9", source="shop.pdf"),
        ]
    )
    # The fake embedder only "understands" refund/shipping: by meaning alone, page 1 wins
    best, _score = store.search("refund for order 4711", k=1)[0]
    assert best.location == "page 9"  # the exact words "order 4711" lift it to first place