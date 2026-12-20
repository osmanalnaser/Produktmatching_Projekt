"""Normalization stage: crawl CSV (any shop) -> list[CanonicalRecord].

This is the only place that knows shop-specific quirks (column names, brand
contamination, used-product exclusion, join-code shape). The engine downstream
sees uniform records.
"""
from __future__ import annotations
import hashlib
import re
import pandas as pd

from .config import SHOP_CONFIGS, BRAND_ALIASES, FX_RATES, JUNK_BRANDS
from .schema import CanonicalRecord

_WS = re.compile(r"\s+")
# Markers where scraped fields bleed into GPSR / cross-sell boilerplate.
_GPSR_MARKERS = (
    "Verantwortliche Person", "Kunden, die diesen Artikel", "Kunden kauften auch",
    "Responsible person", "d.o.o.",
)


def _collapse(s: str) -> str:
    return _WS.sub(" ", s).strip()


def clean_text(s) -> str:
    """Cut a scraped string at the first boilerplate marker and collapse whitespace."""
    if not isinstance(s, str):
        return ""
    cut = len(s)
    for m in _GPSR_MARKERS:
        i = s.find(m)
        if i != -1:
            cut = min(cut, i)
    return _collapse(s[:cut])


def n1(x) -> str:
    """Aggressive key normalization for exact code joins."""
    return str(x).strip().lower().replace(" ", "")


def canonical_brand(s) -> str | None:
    """Map a raw brand string to its canonical form via the alias table."""
    if not isinstance(s, str) or not s.strip():
        return None
    key = _collapse(s.lower())
    if key in JUNK_BRANDS:              # e.g. "brak" (PL for "none")
        return None
    if key in BRAND_ALIASES:
        return BRAND_ALIASES[key]
    # try the leading token too (e.g. "Celestron Telescopes")
    first = key.split(" ")[0]
    if first in BRAND_ALIASES:
        return BRAND_ALIASES[first]
    return s.strip().title()


def extract_brand_from_name(name: str, brand_surface: list[tuple[str, str]]) -> str | None:
    """Find the longest known brand surface form occurring in the name (word-bounded).

    brand_surface: list of (surface_lower, canonical) sorted by length desc.
    """
    nlow = _collapse(name.lower())
    for surface, canon in brand_surface:
        if re.search(r"(?<![a-z0-9])" + re.escape(surface) + r"(?![a-z0-9])", nlow):
            return canon
    return None


def normalize_join_keys(value, strategy: str) -> list[str]:
    if strategy == "none" or not isinstance(value, str) or not value.strip():
        return []
    raw = n1(value)
    keys = [raw] if raw else []
    if "strip2" in strategy and len(value) > 2:
        k2 = n1(value[2:])
        if k2 and k2 not in keys:
            keys.append(k2)
    return keys


def _parse_price(x) -> float | None:
    if not isinstance(x, str) or not x.strip():
        return None
    s = x.strip().replace("\u20ac", "").replace(" ", "")
    # handle "1.234,56" and "1234.56" and "1234,56"
    if "," in s and "." in s:
        s = s.replace(".", "").replace(",", ".")
    elif "," in s:
        s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def strip_prefixes(name: str, prefixes: tuple[str, ...]) -> str:
    """Remove sale/banner prefixes (e.g. 'SOLDE - ') that are not part of the product name."""
    out = name
    changed = True
    while changed:                      # a row may carry the banner more than once
        changed = False
        for p in prefixes:
            if p and out.lower().startswith(p.lower()):
                out = out[len(p):].lstrip(" -")
                changed = True
    return out.strip()


def _to_eur(value: float | None, currency: str) -> float | None:
    """Convert a source-currency price into EUR using FX_RATES."""
    if value is None:
        return None
    rate = FX_RATES.get(currency)
    if rate is None:                    # unknown currency -> keep the raw number, flag upstream
        return value
    return round(value * rate, 2)


def _source_hash(name: str, brand: str | None) -> str:
    base = f"{_collapse(name.lower())}|{(brand or '').lower()}"
    return hashlib.sha1(base.encode("utf-8")).hexdigest()[:16]


def _detect_encoding(csv_path: str) -> str:
    """Pick a working encoding for the file.

    Crawls are written as UTF-8, but as soon as a CSV is opened and re-saved in
    Excel (Windows), it usually becomes cp1252 - then bytes like 0x96 ('-') break
    a strict UTF-8 read. Try the plausible encodings in order; latin-1 never fails
    and serves as the last resort.
    """
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            with open(csv_path, "r", encoding=enc) as f:
                f.read()
            return enc
        except UnicodeDecodeError:
            continue
    return "latin-1"


def _detect_sep(csv_path: str, default: str, encoding: str) -> str:
    """Sniff the delimiter from the header line; fall back to the configured one.

    Different exports of the same shop can use ',' or ';' (German Excel defaults
    to ';'), so we don't rely on the config value alone.
    """
    with open(csv_path, "r", encoding=encoding, errors="replace") as f:
        head = f.readline()
    counts = {d: head.count(d) for d in (";", ",", "\t", "|")}
    best = max(counts, key=counts.get)
    return best if counts[best] > 0 else default


def _s(v) -> str:
    """Safely coerce any cell value (str, NaN/float, None) to a stripped string."""
    if not isinstance(v, str):
        return ""
    return v.strip()


def load_crawl(shop: str, csv_path: str, brand_surface: list[tuple[str, str]],
               known_brands_lc: set[str]) -> tuple[list[CanonicalRecord], dict]:
    """Read one crawl and return (records, stats).

    brand_surface / known_brands_lc come from the catalog (see catalog.py) so
    that brand extraction and validation use the real Astroshop brand universe.
    """
    if shop not in SHOP_CONFIGS:
        raise KeyError(f"unknown shop {shop!r}; known: {list(SHOP_CONFIGS)}")
    cfg = SHOP_CONFIGS[shop]
    enc = _detect_encoding(csv_path)
    sep = _detect_sep(csv_path, cfg.sep, enc)
    df = pd.read_csv(csv_path, sep=sep, dtype=str, engine="python",
                     on_bad_lines="skip", encoding=enc)

    records: list[CanonicalRecord] = []
    seen: set[str] = set()
    stats = dict(rows=len(df), encoding=enc, sep=sep, dropped_prefix=0, dropped_invalid=0,
                 brand_from_col=0, brand_from_name=0, brand_missing=0, duplicates=0)

    for _, row in df.iterrows():
        comp_id = _s(row.get(cfg.comp_id_col))
        name = clean_text(row.get(cfg.name_col))
        if not comp_id or not name:
            stats["dropped_invalid"] += 1
            continue
        if cfg.drop_name_prefix and name.startswith(cfg.drop_name_prefix):
            stats["dropped_prefix"] += 1
            continue
        if cfg.strip_name_prefixes:
            name = strip_prefixes(name, cfg.strip_name_prefixes)
            if not name:                       # nothing left after removing the banner
                stats["dropped_invalid"] += 1
                continue
        if cfg.size_col:                       # variant (colour/size) distinguishes the product
            size = _s(row.get(cfg.size_col))
            if size:
                name = f"{name} {size}"
        if comp_id in seen:
            stats["duplicates"] += 1
            continue
        seen.add(comp_id)

        # brand: trust the column only if it resolves to a known brand; else extract from name
        brand = None
        if cfg.brand_trusted:
            cand = canonical_brand(clean_text(row.get(cfg.brand_col)))
            if cand and cand.lower() in known_brands_lc:
                brand = cand
                stats["brand_from_col"] += 1
        if brand is None:
            brand = extract_brand_from_name(name, brand_surface)
            if brand is not None:
                stats["brand_from_name"] += 1
        if brand is None:
            stats["brand_missing"] += 1

        join_raw = row.get(cfg.join_code_col) if cfg.join_code_col else None
        rec = CanonicalRecord(
            shop=shop, comp_id=comp_id, name=name, brand=brand, lang=cfg.lang,
            price=_to_eur(_parse_price(row.get(cfg.price_col)), cfg.currency),
            currency="EUR",                    # everything is normalized to EUR
            join_keys=normalize_join_keys(join_raw, cfg.join_strategy),
            code=(_s(join_raw) or comp_id),
            url=(_s(row.get(cfg.url_col)) or None if cfg.url_col else None),
            availability=(_s(row.get(cfg.availability_col)) or None if cfg.availability_col else None),
            source_hash=_source_hash(name, brand),
            # unknown brand or missing price -> normalization is unsure, surface it
            needs_review=(brand is None or _to_eur(_parse_price(row.get(cfg.price_col)),
                                                   cfg.currency) is None),
        )
        if rec.price is None:
            stats["price_missing"] = stats.get("price_missing", 0) + 1
        try:
            rec.validate()
        except ValueError:
            stats["dropped_invalid"] += 1
            continue
        records.append(rec)

    return records, stats
