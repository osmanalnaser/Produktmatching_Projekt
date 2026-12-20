"""Canonical data contract shared between normalization and the engine.

The engine ONLY ever reads CanonicalRecord. Anything the engine would need to
branch on per shop is represented here as a value (lang, join_keys, brand, ...),
never as shop-specific code in the engine.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class CanonicalRecord:
    shop: str
    comp_id: str                       # stable identity of the product within the shop (tracking key)
    name: str
    brand: Optional[str]               # canonical brand, or None if unknown
    lang: str                          # retrieval language (catalog name column)
    price: Optional[float]
    currency: str
    join_keys: list[str] = field(default_factory=list)   # normalized codes for the ID-join
    code: Optional[str] = None         # human-readable display code (e.g. HAN, SKU); may be
                                        # empty/duplicated across rows, so NOT used as comp_id
    url: Optional[str] = None
    availability: Optional[str] = None
    source_hash: str = ""              # hash of the matchable content; used to detect changes
    needs_review: bool = False         # set when normalization is unsure (e.g. brand missing)
    notes: str = ""

    def validate(self) -> None:
        if not self.shop or not self.comp_id:
            raise ValueError(f"record missing shop/comp_id: {self}")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(f"record {self.shop}/{self.comp_id} has empty name")
        if self.lang not in {"DE", "EN", "ES", "FR", "IT", "NL", "PL", "PT", "RO", "SE"}:
            raise ValueError(f"record {self.comp_id}: unknown lang {self.lang!r}")


@dataclass
class MatchResult:
    shop: str
    comp_id: str
    product_id: Optional[str]          # matched Astroshop product_id, or None
    confidence: float
    method: str                        # "id_join" | "llm" | "fuzzy" | "none"
    status: str                        # "auto" | "review" | "no_match" | "confirmed"
    reason: str = ""
    score: Optional[float] = None      # retrieval score of the chosen candidate
    name_hash: str = ""
    comp_name: str = ""
    comp_price: Optional[float] = None
    comp_code: str = ""                # human-readable code shown in Excel (e.g. HAN, SKU)
    is_new: bool = False               # first appeared in the most recent crawl run

    def as_row(self) -> dict:
        return asdict(self)
