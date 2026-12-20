# product_matcher

Ein konfigurierbares Script, das aus **jedem** Wettbewerber-Crawl + 
Produktliste eine Matching-Tabelle erzeugt. Ein Shop = ein Config-Block;
die Engine bleibt unverändert.

## Architektur (3-Schichten-Trichter)

1. **ID-Join** (`engine._id_join`) – `join_keys` → `supplier_product_id`, marken­gesichert.
   Skimmt die exakten Treffer kostenlos ab.
2. **Retrieval** (`retrieval.py`) – verengt ~30k Katalog auf Top-K. Embeddings (semantisch,
   mehrsprachig) als Default, Fuzzy (`rapidfuzz`) als Offline-Fallback und Hybrid-Booster.
3. **LLM-Richter** (`judge.py`) – `gpt-5-mini`, Structured Output. Wählt **einen** Kandidaten
   per Index (oder `null`) → kann keine product_id halluzinieren.

Routing nach Konfidenz → `auto` / `review` / `no_match`. Ausgabe: product_id in Spalte B
(hartkodiert, manuell überschreibbar), Rest der Zeile als Excel-Formeln.

## Dateien

| Modul | Zweck |
|---|---|
| `config.py` | **Pro-Shop-Adapter** + Schwellen + Marken-Aliase. Hier wächst alles Shop-Wissen. |
| `schema.py` | `CanonicalRecord` (Datenvertrag) + `MatchResult`. |
| `normalize.py` | Crawl-CSV → kanonische Records (Spalten-Mapping, Marken-Logik, Cleaning). |
| `catalog.py` | Aktiver Katalog, `supplier_product_id`-Index, Marken-Universum, Sprach-Korpora. |
| `retrieval.py` | Fuzzy- / Embedding- / Hybrid-Retriever (Embeddings auf Platte gecacht). |
| `judge.py` | LLM-Richter mit JSON-Schema + Index-Validierung. |
| `openai_io.py` | OpenAI-Wrapper (Batch-Embeddings, Structured Chat, Retry/Backoff). Lazy. |
| `store.py` | sqlite-Match-Store + Diff/Upsert/Confirm/Backlog. |
| `engine.py` | 3-Schichten-Matching, inkrementeller Lauf, Backlog-Rematching. |
| `export.py` | xlsx im TS-Format (INDEX/MATCH-Lookups, Diff-Formeln). |
| `evaluate.py` | Recall@K gegen TS-Ground-Truth. |
| `run.py` | CLI-Einstieg. |

## Installation

```bash
pip install pandas openpyxl rapidfuzz openai
export OPENAI_API_KEY=sk-...        # nur für Embeddings + Richter; sonst läuft Offline-Modus
```

## Nutzung

```bash
# Ein Crawl matchen (inkrementell), xlsx schreiben – nutzt OpenAI, wenn Key gesetzt
python -m product_matcher.run --shop wettbewerber \
  --crawl Wettbewerber.csv \
  --catalog Produktliste.xlsx \
  --multilingual prachvarianten.xlsx \
  --out Matching_Wettbewerber.xlsx

# Ohne OpenAI (nur Fuzzy-Routing, deterministisch)
python -m product_matcher.run --shop wettbewerber --crawl wettbewerber.csv ... --no-llm --no-embeddings

# Backlog (no_match/review) gegen den aktuellen Katalog neu prüfen
python -m product_matcher.run --shop wettbewerber --crawl Wettbewerber_latest.csv ... --backlog

# Retriever-Recall an TS-Labels messen
python -m product_matcher.run --eval --ts-crawl wettbwerber.csv --catalog ... --multilingual ...
```


## Neuen Shop hinzufügen

Nur einen Block in `config.py → SHOP_CONFIGS` ergänzen:

```python
"neuershop": ShopConfig(
    sep=";", comp_id_col="SKU", name_col="name", brand_col="brand",
    price_col="price_vk_eur", join_code_col="SKU", join_strategy="raw",
    brand_trusted=True,     # False, wenn die brand-Spalte Müll ist (→ aus Name extrahieren)
    lang="DE",              # Sprache der Namen (steuert die Katalog-Sprachspalte)
    drop_name_prefix=None,  # z.B. "Usato" für Gebraucht-Listings
),
```

Danach kurz `--eval`-artig den Recall prüfen. Engine, Store, Export bleiben unangetastet.

## Inkrementell / laufende Crawls

`run_crawl` diff't gegen den Store (Schlüssel `(shop, comp_id)`):
**neu** → volle Engine; **unverändert** (`name_hash` gleich) → nur Preis/last_seen; **Name geändert**
→ neu matchen; **verschwunden** → als `disappeared` markiert. `confirmed` (Mensch hat
„Überprüfung OK?" gesetzt → `store.confirm(...)`) wird nie überschrieben und wächst als
Ground-Truth. Der Katalog wächst auch → `--backlog` läuft `no_match`/`review` periodisch erneut.

**Automatisches Upgrade:** Sobald der KI-Richter verfügbar ist (Key gesetzt), werden gespeicherte
`fuzzy`/`none`-Ergebnisse beim nächsten Lauf **neu bewertet** (`upgraded` in der Zusammenfassung).
`id_join`- und `confirmed`-Treffer bleiben unangetastet. So wird ein erster Offline-Lauf beim
ersten OpenAI-Lauf automatisch auf LLM-Qualität gehoben — ohne den Store zu löschen.
`--rematch` erzwingt komplettes Neu-Matchen (außer `confirmed`).

## Zuverlässigkeit messen

`--eval` misst an den TS-Labels, wie gut die Namen-Pipeline ist:
- **Retriever-Recall@K** (immer, auch offline)
- **Pipeline-Präzision** (mit Key): `auto_precision` = Anteil korrekter Auto-Treffer im Namen-Pfad.
  Offline-Fuzzy liegt hier bei ~0.33; damit lassen sich `LLM_AUTO_ACCEPT`/`LLM_REVIEW_MIN` justieren.

## Getestet vs. braucht Key

Offline verifiziert (an euren echten Dateien): Katalog-Load, Normalisierung, ID-Join, Fuzzy-
Retrieval, Store/Diff, xlsx-Export (0 Formelfehler), Recall-Harness. Embeddings + LLM-Richter
sind implementiert, aktivieren sich mit `OPENAI_API_KEY`.

## Gewählte Defaults (in `config.py`)

`RETRIEVAL_TOP_K=15`, LLM-Auto ≥ 0.90 / Review ≥ 0.60, Fuzzy-Auto ≥ 92 / Review ≥ 75,
`EMBEDDING_MODEL="text-embedding-3-small"`, `LLM_MODEL="gpt-5-mini"`.
