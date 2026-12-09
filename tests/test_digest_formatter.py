"""Tests for Markdown assembly and the offline (dry-run) summariser."""

from tools import digest_formatter as df


def test_abstract_snippet_short_unchanged():
    assert df._abstract_snippet("short", 250) == "short"


def test_abstract_snippet_truncates_long():
    snippet = df._abstract_snippet("x" * 300, 250)
    assert snippet.endswith("...")
    assert len(snippet) == 253


def test_assemble_markdown():
    papers = [
        {"title": "T1", "matched": ["similarity=0.90"], "summary": "S1", "url": "http://u1"},
        {"title": "T2", "matched": ["similarity=0.50"], "summary": "S2", "url": "http://u2"},
    ]
    md = df._assemble(papers)
    assert "# ArXiv Digest" in md
    assert "## 1. T1" in md
    assert "## 2. T2" in md
    assert "**Matched:** similarity=0.90" in md
    assert "http://u2" in md


def test_summarise_papers_dry_uses_abstract_not_llm():
    state = {
        "messages": [],
        "raw_papers": [],
        "digest": "",
        "relevant_papers": [
            {"title": "T", "abstract": "abstract text", "matched": ["similarity=0.9"], "url": "u"}
        ],
    }
    out = df.summarise_papers_dry(state)
    assert out["relevant_papers"][0]["summary"] == "abstract text"
    assert out["digest"]
    assert "## 1. T" in out["digest"]
