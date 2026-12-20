"""Thin OpenAI wrapper. Lazily imported so the rest of the pipeline (ID-join,
fuzzy retrieval, store, export, eval) runs fully offline without the package
or an API key.
"""
from __future__ import annotations
import json
import os
import random
import time

from .config import EMBEDDING_MODEL, EMBEDDING_BATCH, LLM_MAX_RETRIES


def load_api_key_from_file(path: str, required: bool = True) -> str | None:
    """Read an OpenAI API key from a plain text file (e.g. runs/API_Key.txt) and put
    it into os.environ, so the rest of the pipeline (and the official OpenAI client)
    picks it up the normal way.

    required=False: a missing file is not an error - the pipeline simply runs offline.
    """
    if not os.path.exists(path):
        if required:
            raise FileNotFoundError(f"API-Key-Datei nicht gefunden: {path}")
        print(f"Hinweis: {path} nicht gefunden -> Offline-Modus (nur Fuzzy).", flush=True)
        return None
    with open(path, "r", encoding="utf-8") as f:
        key = f.read().strip()
    if not key:
        if required:
            raise ValueError(f"API-Key-Datei ist leer: {path}")
        print(f"Hinweis: {path} ist leer -> Offline-Modus.", flush=True)
        return None
    os.environ["OPENAI_API_KEY"] = key
    return key


def has_openai() -> bool:
    if not os.environ.get("OPENAI_API_KEY"):
        return False
    try:
        import openai  # noqa: F401
        return True
    except ImportError:
        return False


_client = None


def get_client():
    global _client
    if _client is None:
        from openai import OpenAI
        _client = OpenAI()  # reads OPENAI_API_KEY from env
    return _client


def _with_retry(fn):
    """Exponential backoff with jitter on transient OpenAI errors."""
    import openai
    transient = (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError,
                 openai.InternalServerError)
    last = None
    for attempt in range(LLM_MAX_RETRIES):
        try:
            return fn()
        except transient as e:           # retryable
            last = e
            time.sleep(min(60, 2 ** attempt) + random.random())
        except openai.APIStatusError as e:
            if e.status_code in (429, 500, 502, 503):
                last = e
                time.sleep(min(60, 2 ** attempt) + random.random())
            else:
                raise
    raise RuntimeError(f"OpenAI call failed after {LLM_MAX_RETRIES} retries: {last}")


def embed_texts(texts: list[str], model: str = EMBEDDING_MODEL):
    """Embed a list of strings; returns an (N, d) float32 numpy array (L2-normalized)."""
    import numpy as np
    client = get_client()
    out = []
    for i in range(0, len(texts), EMBEDDING_BATCH):
        chunk = [t if t.strip() else " " for t in texts[i:i + EMBEDDING_BATCH]]
        resp = _with_retry(lambda: client.embeddings.create(model=model, input=chunk))
        out.extend(d.embedding for d in resp.data)
    arr = np.asarray(out, dtype="float32")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


def chat_structured(model: str, system: str, user: str, schema: dict) -> dict:
    """One structured-output completion. Returns the parsed JSON object."""
    client = get_client()
    resp = _with_retry(lambda: client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
        response_format={"type": "json_schema",
                         "json_schema": {"name": "match", "strict": True, "schema": schema}},
    ))
    return json.loads(resp.choices[0].message.content)
