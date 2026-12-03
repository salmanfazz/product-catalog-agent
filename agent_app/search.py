"""Hybrid product search (keyword + sentence embeddings) and the select / clarify decision.

Scoring, per product (all parts in 0..1):
- kw    = fraction of query tokens that are substrings of normalise(name + " " + code); a plural
          also counts by its singular
- exact = normalise(query) equals normalise(code) (the default, `exact_code_only=True`); with
          `exact_code_only=False` (the rule before the tuning change) also when it is a substring of
          normalise(name + " " + code). Why: docs/eval-notes.md, "The one tuning change".
- sem   = cosine(query, name + category + description), clipped to 0..1
- score = (w_sem*sem + w_kw*kw + exact_bonus*exact + both_bonus*[sem > t and kw > t])
          / (w_sem + w_kw + exact_bonus + both_bonus)          -> also 0..1

`decide` turns the ranking into one of three outcomes:
- no_results: the query has no letters or digits, there are no candidates (e.g. unknown
  category), or the best hit has kw == 0 and sem < min_sem;
- selected: best score >= floor and best - second >= margin (a lone candidate's margin is its score);
- needs_clarification: anything else. Its hits are the best `top_k`. When the best hit has every
  query word in its name or code (counted as for kw), they are only those that do; if it is the
  only one, it and those within `margin` of its score.

The 63 product embeddings are computed once per HybridSearch, on the first query; after
that only the query is embedded. `rank` and `decide` change no shared state once those are
built, and the build (like the embedder's lazy model load) is guarded by a lock, so both
methods are safe to call from worker threads.
"""
from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np

from agent_app.services import Catalog

_DASHES = str.maketrans({"‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "―": "-", "−": "-"})
_SPACES = re.compile(r"\s+")
_TOKEN = re.compile(r"[^\W_]+")  # runs of letters/digits (unicode-aware); "_" is a separator


class Embedder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray:
        """One L2-normalised row per text."""
        ...


class SentenceTransformerEmbedder:
    """all-MiniLM-L6-v2 via sentence-transformers, loaded on the first `encode` call."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer  # heavy import, deferred

                try:  # cached model: load it without contacting the Hub (works with no network)
                    self._model = SentenceTransformer(self.model_name, local_files_only=True)
                except OSError:  # not cached on this machine: download it once
                    self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        model = self._model if self._model is not None else self._load()
        vectors = model.encode(
            list(texts), normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )
        return np.asarray(vectors, dtype=np.float32)


@dataclass(frozen=True)
class SearchConfig:
    w_sem: float = 0.5
    w_kw: float = 0.5
    exact_bonus: float = 0.2
    both_bonus: float = 0.1
    both_threshold: float = 0.3
    floor: float = 0.55
    margin: float = 0.10
    min_sem: float = 0.30  # calibrated on the real model: docs/eval-notes.md, "min_sem calibration"
    top_k: int = 5
    exact_code_only: bool = True  # the eval's one tuning change: docs/eval-notes.md, "Shipped config"


@dataclass(frozen=True)
class Hit:
    id: str
    score: float
    sem: float
    kw: float
    exact: bool


@dataclass(frozen=True)
class Decision:
    status: Literal["selected", "needs_clarification", "no_results"]
    hits: list[Hit]


# ---------------------------------------------------------------- pure scoring functions


def normalise(text: str) -> str:
    """Casefold, map unicode dashes to "-", collapse whitespace runs to one space, trim.

    Used for the exact check and as the haystack for keyword tokens, so "MCB–63A–C"
    (en dashes) matches "mcb-63a-c" and "CBL-PVC-25 " (trailing space) matches "cbl-pvc-25".
    """
    return _SPACES.sub(" ", text.casefold().translate(_DASHES)).strip()


def tokenise(text: str) -> list[str]:
    """Query tokens: runs of letters/digits in the normalised text ("FST-HB-M12X50" -> fst, hb, m12x50)."""
    return _TOKEN.findall(normalise(text))


def _occurs(token: str, haystack: str) -> bool:
    """`token` is a substring of `haystack`; a plural also counts by its singular ("cables" in "cable")."""
    return token in haystack or (len(token) > 3 and token.endswith("s") and token[:-1] in haystack)


def keyword_score(tokens: list[str], haystack: str) -> float:
    """Fraction of `tokens` that occur in `haystack` (already normalised), plurals included."""
    if not tokens:
        return 0.0
    return sum(_occurs(token, haystack) for token in tokens) / len(tokens)


def is_exact(norm_query: str, norm_code: str, norm_name_code: str) -> bool:
    """Normalised query equals the normalised code or is a substring of normalised name + code."""
    if not norm_query:
        return False
    return norm_query == norm_code or norm_query in norm_name_code


def merge_score(sem: float, kw: float, exact: bool, config: SearchConfig) -> float:
    """Weighted sum divided by the sum of the weights, so the result stays in 0..1."""
    t = config.both_threshold
    both = sem > t and kw > t
    total = config.w_sem * sem + config.w_kw * kw + config.exact_bonus * exact + config.both_bonus * both
    return total / (config.w_sem + config.w_kw + config.exact_bonus + config.both_bonus)


# ---------------------------------------------------------------- search


class HybridSearch:
    def __init__(self, catalog: Catalog, config: SearchConfig = SearchConfig(), embedder: Embedder | None = None) -> None:
        self.catalog = catalog
        self.config = config
        self._embedder: Embedder = embedder if embedder is not None else SentenceTransformerEmbedder()
        rows = catalog.all()
        self._ids: list[str] = [str(row["id"]) for row in rows]
        self._index = {product_id: i for i, product_id in enumerate(self._ids)}
        self._codes = [normalise(str(row.get("code") or "")) for row in rows]
        self._name_codes = [normalise(f'{row.get("name") or ""} {row.get("code") or ""}') for row in rows]
        self._doc_texts = [
            f'{row.get("name") or ""} {row.get("category") or ""} {row.get("description") or ""}' for row in rows
        ]
        self._vectors: np.ndarray | None = None
        self._lock = threading.Lock()

    def _product_vectors(self) -> np.ndarray:
        if self._vectors is None:
            with self._lock:
                if self._vectors is None:
                    self._vectors = self._embedder.encode(self._doc_texts)
        return self._vectors

    def _ranked(self, query: str, category: str | None) -> list[Hit]:
        """Every candidate product, best first (score descending, then id ascending)."""
        tokens = tokenise(query)
        if not tokens:
            return []
        if category is None:
            candidates = list(range(len(self._ids)))
        else:
            candidates = [self._index[str(row["id"])] for row in self.catalog.in_category(category)]
        if not candidates:
            return []

        vectors = self._product_vectors()
        query_vector = self._embedder.encode([query])[0]
        sims = np.clip(vectors[candidates] @ query_vector, 0.0, 1.0)
        norm_query = normalise(query)

        hits = []
        for i, sem in zip(candidates, sims):
            sem = float(sem)
            kw = keyword_score(tokens, self._name_codes[i])
            if self.config.exact_code_only:
                exact = norm_query == self._codes[i]  # norm_query is non-empty: tokens exist
            else:
                exact = is_exact(norm_query, self._codes[i], self._name_codes[i])
            hits.append(Hit(self._ids[i], merge_score(sem, kw, exact, self.config), sem, kw, exact))
        hits.sort(key=lambda hit: (-hit.score, hit.id))
        return hits

    def rank(self, query: str, category: str | None = None, limit: int = 5) -> list[Hit]:
        return self._ranked(query, category)[: max(limit, 0)]

    def decide(self, query: str, category: str | None = None) -> Decision:
        cfg = self.config
        ranked = self._ranked(query, category)
        if not ranked:
            return Decision("no_results", [])
        best = ranked[0]
        if best.kw == 0 and best.sem < cfg.min_sem:
            return Decision("no_results", [])
        hits = ranked[: cfg.top_k]
        lead = best.score - ranked[1].score if len(ranked) > 1 else best.score
        if best.score >= cfg.floor and lead >= cfg.margin:
            return Decision("selected", hits)
        tokens = tokenise(query)
        full = [hit for hit in hits if keyword_score(tokens, self._name_codes[self._index[hit.id]]) == 1]
        if best in full:  # the best hit has every query word: do not pad the choices with weaker ones
            hits = full if len(full) > 1 else [hit for hit in hits if hit == best or best.score - hit.score < cfg.margin]
        return Decision("needs_clarification", hits)
