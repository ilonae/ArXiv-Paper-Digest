"""Tests for the SQLite seen-papers store."""

import sqlite3

from tests.conftest import make_state
from tools import memory


def _paper(pid, title="P", cat="cs.LG"):
    return {
        "title": title,
        "abstract": "",
        "url": f"https://arxiv.org/abs/{pid}",
        "category": cat,
    }


def test_extract_id():
    assert memory._extract_id("https://arxiv.org/abs/2401.00001") == "2401.00001"
    assert memory._extract_id("https://arxiv.org/pdf/2401.00002v2") == "2401.00002v2"
    # Non-arxiv URLs fall back to the full URL
    assert memory._extract_id("https://example.com/foo") == "https://example.com/foo"


def test_filter_unseen_then_mark_seen(tmp_path, monkeypatch):
    monkeypatch.setattr(memory, "DB_PATH", tmp_path / "seen.db")
    papers = [_paper("2401.00001"), _paper("2401.00002")]

    # First run: the store is empty, so every paper is new.
    first = memory.filter_unseen(make_state(papers))
    assert len(first["raw_papers"]) == 2

    memory.mark_seen(first)

    # Second run with the same papers: all have been seen.
    second = memory.filter_unseen(make_state(papers))
    assert second["raw_papers"] == []


def test_mark_seen_dedups_duplicate_ids(tmp_path, monkeypatch):
    monkeypatch.setattr(memory, "DB_PATH", tmp_path / "seen.db")
    dup = _paper("2401.00001")

    memory.mark_seen(make_state([dup, dup, dup]))

    with sqlite3.connect(tmp_path / "seen.db") as conn:
        count = conn.execute("SELECT count(*) FROM seen_papers").fetchone()[0]
    assert count == 1


def test_mark_seen_empty_is_noop(tmp_path, monkeypatch):
    monkeypatch.setattr(memory, "DB_PATH", tmp_path / "seen.db")
    state = make_state([])
    out = memory.mark_seen(state)
    assert out is state  # returns unchanged, no DB file created
    assert not (tmp_path / "seen.db").exists()
