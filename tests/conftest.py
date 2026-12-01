"""Shared fixtures: an offline stand-in embedder and a `search` over the real catalog.

Other test files use them like this:
    from tests.conftest import FakeEmbedder        # to build their own HybridSearch
    def test_x(search): search.rank("hex bolt")    # fixture: real catalog + FakeEmbedder
"""
from __future__ import annotations

import hashlib
import re

import numpy as np
import pytest

from agent_app.search import HybridSearch, SearchConfig
from agent_app.services import Catalog

_TOKEN = re.compile(r"[^\W_]+")


class FakeEmbedder:
    """Hashed bag-of-words vectors: deterministic, offline, no model download.

    Each lowercase alphanumeric token adds 1 to one of `dim` buckets chosen by a stable
    (md5) hash, then rows are L2-normalised. Texts with no tokens embed as the zero vector,
    so their cosine with anything is 0. The large `dim` keeps accidental bucket collisions
    (which would fake a similarity) rare.
    """

    def __init__(self, dim: int = 4096) -> None:
        self.dim = dim
        self.calls: list[int] = []  # number of texts per encode call, for tests that count

    def _bucket(self, token: str) -> int:
        return int.from_bytes(hashlib.md5(token.encode("utf-8")).digest()[:8], "big") % self.dim

    def encode(self, texts: list[str]) -> np.ndarray:
        self.calls.append(len(texts))
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in _TOKEN.findall(text.casefold()):
                out[row, self._bucket(token)] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        np.divide(out, norms, out=out, where=norms > 0)
        return out


@pytest.fixture
def search() -> HybridSearch:
    """HybridSearch over the real 63-row catalog with the fake embedder and default config.

    Fine for `rank`; tests of `decide` build their own HybridSearch with an explicit config.
    """
    return HybridSearch(Catalog(), config=SearchConfig(), embedder=FakeEmbedder())
