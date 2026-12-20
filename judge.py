"""LLM judge (Layer 3): given a competitor product and K catalog candidates,
pick the one that is the SAME physical product, or null.

The model returns an INDEX into the candidate list (never a free-form id), and
we validate that index is in range -> structurally impossible to hallucinate a
product_id.
"""
from __future__ import annotations

from .config import LLM_MODEL
from .catalog import Catalog
from .schema import CanonicalRecord
from . import openai_io

_SYSTEM = (
    "You are a product-matching expert for ... "
    "Decide which catalog candidate, if any, is the SAME physical product as the "
    "competitor product. Judge by brand, model name/number, aperture and focal "
    "length, and key specifications - not merely by similar words. Different "
    "variants (e.g. different model code, mount, size, or coating) are NOT a match. "
    "Product names may be in different languages; match on meaning. "
    "Return the index of the matching candidate, or null if none is a confident match, "
    "with a calibrated confidence in [0,1]."
)

_SCHEMA = {
    "type": "object",
    "properties": {
        "match_index": {"type": ["integer", "null"],
                        "description": "0-based index of the matching candidate, or null"},
        "confidence": {"type": "number"},
        "reason": {"type": "string"},
    },
    "required": ["match_index", "confidence", "reason"],
    "additionalProperties": False,
}


def _fmt_price(p):
    return f"{p:.2f}" if isinstance(p, (int, float)) else "?"


class LLMJudge:
    def __init__(self, catalog: Catalog, model: str = LLM_MODEL):
        self.catalog = catalog
        self.model = model

    def _user_prompt(self, rec: CanonicalRecord, candidates: list[tuple[str, float]]) -> str:
        lines = [
            "COMPETITOR PRODUCT:",
            f"  name:  {rec.name}",
            f"  brand: {rec.brand or 'unknown'}",
            f"  price: {_fmt_price(rec.price)} {rec.currency}",
            "",
            "CANDIDATES (choose at most one by index):",
        ]
        df = self.catalog.df.set_index("product_id")
        for i, (pid, _) in enumerate(candidates):
            row = df.loc[pid] if pid in df.index else None
            name = row["name"] if row is not None else "?"
            brand = self.catalog.brand_of(pid) or "?"
            lines.append(f"  [{i}] {name}  | brand: {brand} | id: {pid}")
        return "\n".join(lines)

    def judge(self, rec: CanonicalRecord, candidates: list[tuple[str, float]]):
        """Return (product_id|None, confidence, reason). Raises if OpenAI unavailable."""
        if not candidates:
            return None, 0.0, "no candidates"
        data = openai_io.chat_structured(
            self.model, _SYSTEM, self._user_prompt(rec, candidates), _SCHEMA)
        idx = data.get("match_index")
        conf = float(data.get("confidence") or 0.0)
        reason = (data.get("reason") or "")[:300]
        if idx is None or not isinstance(idx, int) or not (0 <= idx < len(candidates)):
            return None, conf, reason or "no confident match"
        return candidates[idx][0], conf, reason
