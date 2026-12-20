"""CLI entrypoint.

Examples
--------
# match one crawl (incremental), write xlsx; uses OpenAI if OPENAI_API_KEY is set
python -m product_matcher.run --shop wettbewerber --crawl wettbewerber.csv \
       --catalog Produktliste.xlsx --multilingual Sprachvarianten.xlsx

# force offline (no embeddings, fuzzy routing only)
python -m product_matcher.run --shop wettbewerber --crawl wettbewerber.csv ... --no-llm --no-embeddings

# re-attempt the no_match/review backlog against the current catalog
python -m product_matcher.run --shop wettbewerber --crawl wettbewerber_latest.csv ... --backlog

# measure retriever recall against TS ground truth
python -m product_matcher.run --eval --wettbewerber wettbewerber.csv --catalog ... --multilingual ...
"""
from __future__ import annotations
import argparse
import os

from .catalog import Catalog
from .normalize import load_crawl
from .retrieval import HybridRetriever
from .store import MatchStore
from .engine import MatchEngine
from .export import export_matching_xlsx
from . import openai_io


def _build(catalog, use_embeddings, use_llm, cache_dir=".cache_embeddings"):
    retriever = HybridRetriever(catalog, use_embeddings=use_embeddings, cache_dir=cache_dir)
    judge = None
    if use_llm:
        from .judge import LLMJudge
        judge = LLMJudge(catalog)
    return retriever, judge


def main(argv=None):
    p = argparse.ArgumentParser(prog="product_matcher")
    from .config import SHOP_CONFIGS
    p.add_argument("--shop", choices=sorted(SHOP_CONFIGS))   # never hard-code the shop list
    p.add_argument("--crawl")
    p.add_argument("--catalog", required=True)
    p.add_argument("--multilingual", required=True)
    p.add_argument("--store", default="matches.db")
    p.add_argument("--cache-dir", default=".cache_embeddings",
                   help="Ordner fuer den Embedding-Cache (absolut angeben, damit er "
                        "unabhaengig vom Arbeitsverzeichnis gefunden wird)")
    p.add_argument("--out", default=None)
    p.add_argument("--backlog", action="store_true")
    p.add_argument("--rematch", action="store_true",
                   help="alle nicht-bestaetigten Produkte neu matchen (ignoriert den unchanged-Cache)")
    p.add_argument("--eval", action="store_true")
    p.add_argument("--wettbewerber-crawl", help="wettbewerber crawl CSV for --eval")
    p.add_argument("--api-key-file", default=None,
                   help=r'Pfad zur API-Key-Datei, z.B. "C:\Projekte\Astroshop\API_Key.txt". '
                        r'Alternativ --base-dir nutzen (dann wird BASE_DIR + \API_Key.txt genommen).')
    p.add_argument("--base-dir", default=None,
                   help=r'Wenn gesetzt und --api-key-file fehlt: Key wird aus BASE_DIR + \API_Key.txt gelesen.')
    p.add_argument("--no-llm", action="store_true", help="skip the LLM judge (offline routing)")
    p.add_argument("--no-embeddings", action="store_true", help="skip OpenAI embeddings (fuzzy only)")
    args = p.parse_args(argv)

    key_file = args.api_key_file or (args.base_dir + r"\API_Key.txt" if args.base_dir else None)
    if key_file:
        openai_io.load_api_key_from_file(key_file)
        print(f"API-Key geladen aus: {key_file}", flush=True)

    print("Lade Katalog ...", flush=True)
    catalog = Catalog(args.catalog, args.multilingual)
    print(f"  aktive Produkte: {len(catalog.df)} | supplier_product_id-Index: "
          f"{len(catalog.supplier_index)}", flush=True)

    if args.eval:
        from .evaluate import recall_at_k, pipeline_precision
        has_ai = openai_io.has_openai()
        use_emb = (not args.no_embeddings) and has_ai
        retriever, _ = _build(catalog, use_embeddings=use_emb, use_llm=False,
                              cache_dir=args.cache_dir)
        print("\nRetriever-Recall (TS Ground Truth):")
        for k, v in recall_at_k(catalog, retriever, args.ts_crawl).items():
            print(f"  {k}: {v}")
        if has_ai and not args.no_llm:
            from .judge import LLMJudge
            print("\nPipeline-Praezision (Namen-Pfad: Retrieval + Richter, ohne ID-Join):")
            for k, v in pipeline_precision(catalog, retriever, LLMJudge(catalog),
                                           args.ts_crawl).items():
                print(f"  {k}: {v}")
        else:
            print("\n(Fuer die Pipeline-Praezision einen OpenAI-Key setzen / --api-key-file nutzen.)")
        return

    has_ai = openai_io.has_openai()
    use_llm = (not args.no_llm) and has_ai
    use_emb = (not args.no_embeddings) and has_ai
    mode = "OpenAI (Embeddings + Richter)" if use_llm else (
           "Embeddings, ohne Richter" if use_emb else "OFFLINE (Fuzzy-Routing)")
    print(f"Modus: {mode}", flush=True)

    retriever, judge = _build(catalog, use_embeddings=use_emb, use_llm=use_llm,
                              cache_dir=args.cache_dir)
    store = MatchStore(args.store)
    engine = MatchEngine(catalog, retriever, store, judge=judge)

    print(f"Normalisiere Crawl ({args.shop}) ...", flush=True)
    records, stats = load_crawl(args.shop, args.crawl, catalog.brand_surface,
                                catalog.known_brands_lc)
    print(f"  Records: {len(records)} | Encoding: {stats.get('encoding')} | "
          f"Trennzeichen: {stats.get('sep')!r}", flush=True)
    print(f"  Marke aus Spalte: {stats['brand_from_col']} | "
          f"aus Name: {stats['brand_from_name']} | fehlt: {stats['brand_missing']}", flush=True)
    rec_by_id = {r.comp_id: r for r in records}

    if args.backlog:
        print("Backlog-Rematching (no_match/review) ...", flush=True)
        summ = engine.run_backlog(records)
    else:
        print("Matching-Lauf ...", flush=True)
        summ = engine.run_crawl(records, force=args.rematch)

    print("\nZusammenfassung:")
    for k, v in summ.items():
        print(f"  {k}: {v}")

    # write the table over the full current state for this shop
    rows = store.all_for_shop(args.shop)
    cur_run = store.current_run(args.shop)
    from .schema import MatchResult
    results = [MatchResult(shop=r["shop"], comp_id=r["comp_id"], product_id=r["product_id"],
                           confidence=r["confidence"] or 0.0, method=r["method"] or "",
                           status=r["status"] or "", reason=r["reason"] or "",
                           score=r["score"], name_hash=r["name_hash"] or "",
                           comp_name=r["comp_name"] or "", comp_price=r["comp_price"],
                           comp_code=(r["comp_code"] or r["comp_id"]),
                           is_new=(r["first_run"] is not None and r["first_run"] == cur_run))
               for r in rows]
    out = args.out or f"Matching_{args.shop}.xlsx"
    written = export_matching_xlsx(args.shop, results, rec_by_id, catalog, out)
    print(f"\nTabelle geschrieben: {written}  ({len(results)} Zeilen)")


if __name__ == "__main__":
    main()
