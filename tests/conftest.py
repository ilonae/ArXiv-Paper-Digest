"""Shared test fixtures — no network, no torch, no Ollama."""

import numpy as np
import pytest


class FakeModel:
    """Stand-in for a sentence-transformers model.

    Maps any text containing "transformer" to one basis vector and everything
    else to an orthogonal one, so cosine similarity is deterministic (1.0 vs 0.0)
    without downloading a real embedding model.
    """

    def encode(self, x, normalize_embeddings=False):
        def vec(s: str) -> np.ndarray:
            return np.array([1.0, 0.0]) if "transformer" in s.lower() else np.array([0.0, 1.0])

        if isinstance(x, (list, tuple)):
            return np.array([vec(s) for s in x])
        return vec(x)


@pytest.fixture
def fake_model():
    return FakeModel()


def make_state(raw_papers=None, relevant_papers=None):
    return {
        "messages": [],
        "raw_papers": raw_papers or [],
        "relevant_papers": relevant_papers or [],
        "digest": "",
    }
