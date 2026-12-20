"""Astroshop catalog: the matching target.

Provides:
  - df               active products (product_id, name, brand, cog, price)
  - supplier_index   normalized supplier_product_id -> product_id (for the ID-join)
  - product_brand    product_id -> canonical brand (for brand-guarding ID-join hits)
  - brand_surface    [(surface_lower, canonical)] sorted by length desc (for extraction)
  - known_brands_lc  set of canonical brands lowercased (for validation)
  - get_corpus(lang) (ids, names) localized retrieval corpus, German fallback
"""
from __future__ import annotations
import pandas as pd

from .config import (CATALOG_COLS, ACTIVE_DELETED_VALUE, MULTILINGUAL_SKIPROWS,
                     LANG_TO_CATALOG_COL)
from .normalize import canonical_brand, n1


class Catalog:
    def __init__(self, produktliste_path: str, multilingual_path: str):
        c = CATALOG_COLS
        pl = pd.read_excel(produktliste_path, sheet_name="data", dtype=str)
        active = pl[pl[c["deleted"]] == ACTIVE_DELETED_VALUE].copy()

        self.df = active.rename(columns={
            c["product_id"]: "product_id", c["name"]: "name", c["brand"]: "brand",
            c["cog"]: "cog", c["price"]: "price",
        })[["product_id", "name", "brand", "cog", "price"]].reset_index(drop=True)

        # supplier_product_id -> product_id (first wins); active products only
        self.supplier_index: dict[str, str] = {}
        for pid, spid in zip(active[c["product_id"]], active[c["supplier_product_id"]]):
            if isinstance(spid, str) and spid.strip():
                self.supplier_index.setdefault(n1(spid), pid)

        # canonical brand per product (for the ID-join brand guard)
        self.product_brand: dict[str, str | None] = {
            pid: canonical_brand(b) for pid, b in zip(self.df["product_id"], self.df["brand"])
        }

        # brand universe for extraction/validation
        canon_brands = {b for b in self.product_brand.values() if b}
        self.known_brands_lc = {b.lower() for b in canon_brands}
        # surface forms = canonical brands + their known lowercase variants
        surfaces = {b.lower(): b for b in canon_brands}
        from .config import BRAND_ALIASES
        for variant, canon in BRAND_ALIASES.items():
            surfaces.setdefault(variant, canon)
        # longest first so "skywatcher" wins over "sky"; drop <3-char surfaces (noisy)
        self.brand_surface = sorted(
            ((s, c) for s, c in surfaces.items() if len(s) >= 3),
            key=lambda kv: len(kv[0]), reverse=True)

        # multilingual names, restricted to the active catalog
        ml = pd.read_excel(multilingual_path, sheet_name="data", dtype=str,
                           skiprows=MULTILINGUAL_SKIPROWS)
        active_ids = set(self.df["product_id"])
        self._ml = ml[ml["product_id"].isin(active_ids)].copy()
        self._corpus_cache: dict[str, tuple[list[str], list[str]]] = {}

  
    def get_corpus(self, lang: str) -> tuple[list[str], list[str]]:
        """Return (product_ids, names) for retrieval in `lang`, German fallback."""
        if lang in self._corpus_cache:
            return self._corpus_cache[lang]
        col = LANG_TO_CATALOG_COL.get(lang, "name")
        de = dict(zip(self.df["product_id"], self.df["name"]))
        ids, names = [], []
        if col in self._ml.columns:
            for pid, loc in zip(self._ml["product_id"], self._ml[col]):
                name = loc if isinstance(loc, str) and loc.strip() else de.get(pid)
                if isinstance(name, str) and name.strip():   # skip NaN / empty names
                    ids.append(pid)
                    names.append(name)
        else:  # lang column absent -> pure German corpus
            for pid, name in de.items():
                if isinstance(name, str) and name.strip():
                    ids.append(pid)
                    names.append(name)
        self._corpus_cache[lang] = (ids, names)
        return ids, names

    def brand_of(self, product_id: str) -> str | None:
        return self.product_brand.get(product_id)
