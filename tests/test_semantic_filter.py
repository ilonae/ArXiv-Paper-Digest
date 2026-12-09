"""Tests for the embedding-based relevance filter (model mocked)."""

from tests.conftest import make_state
from tools import semantic_filter as sf


def _paper(title, abstract="x", url="u"):
    return {"title": title, "abstract": abstract, "url": url, "category": "cs.LG"}


def test_should_summarise():
    assert sf.should_summarise({"relevant_papers": [{}]}) == "continue"
    assert sf.should_summarise({"relevant_papers": []}) == "skip"
    assert sf.should_summarise({}) == "skip"


def test_empty_raw_papers_returns_empty():
    out = sf.filter_relevant(make_state([]))
    assert out["relevant_papers"] == []


def test_empty_anchors_is_guarded(monkeypatch):
    """Default config (no anchors) must not crash on max([])."""
    monkeypatch.setattr(sf, "ANCHORS", [])
    out = sf.filter_relevant(make_state([_paper("A Transformer")]))
    assert out["relevant_papers"] == []


def test_scoring_keeps_only_matching_papers(monkeypatch, fake_model):
    monkeypatch.setattr(sf, "ANCHORS", ["transformer models"])
    monkeypatch.setattr(sf, "SIMILARITY_THRESHOLD", 0.35)
    monkeypatch.setattr(sf, "_encoder", lambda: fake_model)

    papers = [
        _paper("A Transformer for Vision", "a diffusion transformer"),
        _paper("Graph Neural Networks", "molecular property prediction"),
    ]
    out = sf.filter_relevant(make_state(papers))

    titles = [p["title"] for p in out["relevant_papers"]]
    assert titles == ["A Transformer for Vision"]
    kept = out["relevant_papers"][0]
    assert kept["similarity_score"] >= 0.35
    assert kept["matched_anchor"] == "transformer models"
    assert "matched" in kept  # kept so digest_formatter can render it
