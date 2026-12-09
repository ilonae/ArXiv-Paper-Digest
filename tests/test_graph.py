"""End-to-end pipeline test with the feed and embedding model mocked.

Exercises fetch → filter_unseen → semantic filter → dry-run summarise →
save_digest → mark_seen, and confirms dedup across runs.
"""

import types

from langchain_core.messages import HumanMessage


def _init_state():
    return {
        "messages": [HumanMessage(content="run")],
        "raw_papers": [],
        "relevant_papers": [],
        "digest": "",
    }


def test_dry_run_pipeline_and_dedup(tmp_path, monkeypatch, fake_model):
    # 1. Mock the ArXiv feed (no network).
    import feedparser

    def fake_parse(url):
        feed = types.SimpleNamespace()
        feed.entries = [
            {
                "title": "A Transformer for Vision",
                "summary": "a diffusion transformer",
                "link": "https://arxiv.org/abs/2401.00001",
            },
            {
                "title": "Graph Neural Networks",
                "summary": "molecular property prediction",
                "link": "https://arxiv.org/abs/2401.00002",
            },
        ]
        return feed

    monkeypatch.setattr(feedparser, "parse", fake_parse)

    # 2. One category, mocked embedding model + anchors (no torch).
    monkeypatch.setattr("tools.arxiv_fetcher.ARXIV_CATEGORIES", ["cs.LG"])
    import tools.semantic_filter as sf

    monkeypatch.setattr(sf, "ANCHORS", ["transformer models"])
    monkeypatch.setattr(sf, "SIMILARITY_THRESHOLD", 0.35)
    monkeypatch.setattr(sf, "_encoder", lambda: fake_model)

    # 3. Outputs + DB land under a temp cwd.
    monkeypatch.chdir(tmp_path)

    from agent.graph import build_graph

    graph = build_graph(dry_run=True)

    first = graph.invoke(_init_state())
    assert len(first["relevant_papers"]) == 1
    assert first["relevant_papers"][0]["title"] == "A Transformer for Vision"
    assert first["digest"]

    digests = list((tmp_path / "outputs" / "digests").glob("*.md"))
    assert len(digests) == 1
    assert (tmp_path / "outputs" / "seen_papers.db").exists()

    # Second run: both papers already seen -> nothing passes.
    second = graph.invoke(_init_state())
    assert second["raw_papers"] == []
    assert second["relevant_papers"] == []
