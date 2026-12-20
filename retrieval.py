"""Candidate generation (Layer 2): narrow ~30k catalog products to top-K.

Two retrievers behind one interface:
  - FuzzyRetriever      rapidfuzz token_set_ratio (offline, no API)
  - EmbeddingRetriever  OpenAI embeddings + cosine (semantic, multilingual)
HybridRetriever unions both when embeddings are available, else pure fuzzy.

Measured on TS ground truth, fuzzy alone caps near recall@20 ~= 69%, which is
why embeddings are the production default; fuzzy stays as the offline fallback
and as a recall booster in the hybrid.
"""
from __future__ import annotations
import hashlib
import os
import re

from rapidfuzz import process, fuzz

from .config import RETRIEVAL_TOP_K, EMBEDDING_MODEL
from .catalog import Catalog

_KEEP = re.compile(r"[^a-z0-9/.,\"'\- ]")
_WS = re.compile(r"\s+")


def norm(s) -> str:
    if not isinstance(s, str):
        return ""
    s = s.lower()
    for a, b in (("\u201d", '"'), ("\u2033", '"'), ("\u2019", "'"),
                 ("\u2013", "-"), ("\u2014", "-")):
        s = s.replace(a, b)
    return _WS.sub(" ", _KEEP.sub(" ", s)).strip()


class FuzzyRetriever:
    def __init__(self, catalog: Catalog):
        self.catalog = catalog
        self._idx: dict[str, tuple[list[str], list[str]]] = {}   # lang -> (ids, normalized names)

    def _corpus(self, lang: str):
        if lang not in self._idx:
            ids, names = self.catalog.get_corpus(lang)
            self._idx[lang] = (ids, [norm(n) for n in names])
        return self._idx[lang]

    def top_k(self, query: str, lang: str, k: int = RETRIEVAL_TOP_K):
        ids, keys = self._corpus(lang)
        q = norm(query)
        res = process.extract(q, keys, scorer=fuzz.token_set_ratio, limit=k)
        return [(ids[i], float(score)) for _, score, i in res]


class EmbeddingRetriever:
    def __init__(self, catalog: Catalog, cache_dir: str = ".cache_embeddings",
                 model: str = EMBEDDING_MODEL):
        self.catalog = catalog
        self.model = model
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self._mat: dict[str, tuple[list[str], "np.ndarray"]] = {}

    def _matrix(self, lang: str):
        import numpy as np
        from . import openai_io
        if lang in self._mat:
            return self._mat[lang]
        ids, names = self.catalog.get_corpus(lang)
        sig = hashlib.sha1(("\n".join(names) + f"|{self.model}|{lang}").encode("utf-8")).hexdigest()[:16]
        path = os.path.join(self.cache_dir, f"cat_{lang}_{sig}.npy")
        if os.path.exists(path):
            mat = np.load(path)
        else:
            mat = openai_io.embed_texts(names, model=self.model)
            np.save(path, mat)
        self._mat[lang] = (ids, mat)
        return ids, mat

    def top_k(self, query: str, lang: str, k: int = RETRIEVAL_TOP_K):
        import numpy as np
        from . import openai_io
        ids, mat = self._matrix(lang)
        qv = openai_io.embed_texts([query], model=self.model)[0]
        sims = mat @ qv
        top = np.argpartition(-sims, min(k, len(sims) - 1))[:k]
        top = top[np.argsort(-sims[top])]
        return [(ids[i], float(sims[i])) for i in top]


class HybridRetriever:
    """Union of embedding (recall) and a smaller fuzzy slice (lexical anchor)."""
    def __init__(self, catalog: Catalog, use_embeddings: bool,
                 cache_dir: str = ".cache_embeddings"):
        self.fuzzy = FuzzyRetriever(catalog)
        self.embed = EmbeddingRetriever(catalog, cache_dir=cache_dir) if use_embeddings else None

    def top_k(self, query: str, lang: str, k: int = RETRIEVAL_TOP_K):
        if self.embed is None:
            return self.fuzzy.top_k(query, lang, k)
        merged: dict[str, float] = {}
        for pid, _ in self.embed.top_k(query, lang, k):
            merged.setdefault(pid, 0.0)
        for pid, score in self.fuzzy.top_k(query, lang, max(5, k // 3)):
            merged.setdefault(pid, score)
        # order by fuzzy score for display; the LLM judge does the real ranking
        order = self.fuzzy.top_k(query, lang, k)
        ranked = [pid for pid, _ in order if pid in merged]
        ranked += [pid for pid in merged if pid not in set(ranked)]
        score_by = dict(order)
        return [(pid, score_by.get(pid, 0.0)) for pid in ranked[:k]]
