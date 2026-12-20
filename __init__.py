"""Competitor -> Astroshop product matching pipeline.

Design (see also docstrings per module):
  crawl CSV --[normalize]--> canonical records --[engine: 3 layers]--> MatchResult --> sqlite store + xlsx

Layers in the engine:
  1. deterministic ID-join  (join_keys -> supplier_product_id, brand-guarded)   -> free, exact
  2. candidate retrieval    (embeddings primary, fuzzy fallback)  -> ~30k catalog down to top-K
  3. LLM judge              (OpenAI, structured output)           -> picks one candidate or null

Code layer (comments / identifiers / logs) is English by convention.
User-facing deliverables (xlsx headers, console summary) are German.
"""
__version__ = "1.0.0"
