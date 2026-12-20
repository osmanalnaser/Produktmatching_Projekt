"""Central configuration.

The matching ENGINE is shop-agnostic. Everything shop-specific lives here as
data (a SHOP_CONFIGS entry), so adding a new competitor = one new config block,
no engine change.
"""
from __future__ import annotations
from dataclasses import dataclass, field



# Per-shop adapter configuration
@dataclass
class ShopConfig:
    sep: str                      # CSV delimiter (auto-detected too; this is the fallback)
    comp_id_col: str              # STABLE per-product id in the shop (used for tracking/dedup)
    name_col: str
    brand_col: str
    price_col: str
    join_code_col: str | None     # column tried against Astroshop supplier_product_id
    join_strategy: str = "raw"    # "raw" | "raw+strip2" | "none"
    brand_trusted: bool = True    # is the brand column reliable, or must we extract from the name?
    lang: str = "DE"              # which localized catalog name to retrieve against (DE/IT/NL/EN/...)
    currency: str = "EUR"         # source currency; converted to EUR via FX_RATES
    drop_name_prefix: str | None = None    # e.g. "Usato" -> exclude used/second-hand listings
    strip_name_prefixes: tuple[str, ...] = ()   # e.g. "SOLDE - " -> sale banner, not part of the name
    size_col: str | None = None   # variant column appended to the name (e.g. AstroSchweden 'size')
    crawl_name: str = ""          # file stem: <crawl_name>_Produkte.csv
    url_col: str | None = "link"
    availability_col: str | None = "availability"


# Source-currency -> EUR. Update periodically; only shops whose currency != EUR use this.
FX_RATES = {"EUR": 1.0, "SEK": 0.087, "PLN": 0.233}


# Derived from inspecting the four real crawls. Coverage of the ID-join was
# verified empirically
SHOP_CONFIGS: dict[str, ShopConfig] = {

}


# column names, as found in the uploaded exports
CATALOG_COLS = dict(
    
)
# deleted 
ACTIVE_DELETED_VALUE = ""

# Multilingual export has a junk first row ("Warning: Not all the data is shown.")
MULTILINGUAL_SKIPROWS = 1
LANG_TO_CATALOG_COL = {
}


# Matching thresholds / knobs  (chosen defaults)
RETRIEVAL_TOP_K = 15            # candidates handed to the LLM judge

# LLM-judge routing on its returned confidence in [0, 1]
LLM_AUTO_ACCEPT = 0.90          # >= -> auto-accepted
LLM_REVIEW_MIN = 0.60           # [REVIEW_MIN, AUTO) -> human review; below -> no_match

# Offline fallback (no OpenAI key): route on the top fuzzy score in [0, 100]
FUZZY_AUTO_ACCEPT = 92.0
FUZZY_REVIEW_MIN = 75.0

ID_JOIN_CONFIDENCE = 0.99       # confidence assigned to a brand-guarded ID-join hit

# Embeddings
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_BATCH = 1000

# LLM
LLM_MODEL = "gpt-5-mini"
LLM_MAX_WORKERS = 8             # ThreadPoolExecutor size for parallel judging
LLM_MAX_RETRIES = 6


# Brand canonicalization (MARKE_KANONISCH style). Seed map; extend as needed.
BRAND_ALIASES = {
    
}

# Brand-column values that mean "no brand" and must never be trusted.
JUNK_BRANDS = {"brak", "kein eintrag", "sonstige", "divers", "n/a", "-", "missing"}
