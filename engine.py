"""Matching engine. Shop-agnostic: reads CanonicalRecord only.

match_record(): 3 layers (ID-join -> retrieve -> judge), confidence-routed.
run_crawl():    diffs records against the store; only new / name-changed,
                non-confirmed products are (re)matched.
run_backlog():  re-attempts no_match / review against the current catalog,
                because the catalog itself grows over time.
"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor

from .config import (RETRIEVAL_TOP_K, ID_JOIN_CONFIDENCE, LLM_AUTO_ACCEPT, LLM_REVIEW_MIN,
                     FUZZY_AUTO_ACCEPT, FUZZY_REVIEW_MIN, LLM_MAX_WORKERS)
from .catalog import Catalog
from .schema import CanonicalRecord, MatchResult
from .store import MatchStore


class MatchEngine:
    def __init__(self, catalog: Catalog, retriever, store: MatchStore, judge=None):
        self.catalog = catalog
        self.retriever = retriever
        self.store = store
        self.judge = judge          # None -> offline fuzzy routing

    #  layers 
    def _id_join(self, rec: CanonicalRecord) -> str | None:
        """Layer 1: exact code join, brand-guarded against short-key collisions."""
        for key in rec.join_keys:
            pid = self.catalog.supplier_index.get(key)
            if not pid:
                continue
            cat_brand = self.catalog.brand_of(pid)
            # if both brands are known and disagree, reject (kills numeric-code collisions)
            if rec.brand and cat_brand and rec.brand.lower() != cat_brand.lower():
                continue
            return pid
        return None

    def match_record(self, rec: CanonicalRecord) -> MatchResult:
        base = dict(shop=rec.shop, comp_id=rec.comp_id, name_hash=rec.source_hash,
                    comp_name=rec.name, comp_price=rec.price, comp_code=(rec.code or rec.comp_id))

        pid = self._id_join(rec)
        if pid:
            return MatchResult(product_id=pid, confidence=ID_JOIN_CONFIDENCE,
                               method="id_join", status="auto",
                               reason="supplier_product_id match (brand-guarded)", **base)

        candidates = self.retriever.top_k(rec.name, rec.lang, RETRIEVAL_TOP_K)
        if not candidates:
            return MatchResult(product_id=None, confidence=0.0, method="none",
                               status="no_match", reason="no candidates", **base)

        if self.judge is not None:
            pid, conf, reason = self.judge.judge(rec, candidates)
            if pid is None:
                status = "no_match"
            elif conf >= LLM_AUTO_ACCEPT:
                status = "auto"
            elif conf >= LLM_REVIEW_MIN:
                status = "review"
            else:
                status, pid = "no_match", None
            score = dict(candidates).get(pid) if pid else None
            return MatchResult(product_id=pid, confidence=conf, method="llm",
                               status=status, reason=reason, score=score, **base)

        # offline fallback: route on top fuzzy score
        top_pid, top_score = candidates[0]
        if top_score >= FUZZY_AUTO_ACCEPT:
            status = "auto"
        elif top_score >= FUZZY_REVIEW_MIN:
            status = "review"
        else:
            return MatchResult(product_id=None, confidence=top_score / 100.0, method="fuzzy",
                               status="no_match", reason="below fuzzy threshold",
                               score=top_score, **base)
        return MatchResult(product_id=top_pid, confidence=top_score / 100.0, method="fuzzy",
                           status=status, reason="fuzzy top candidate", score=top_score, **base)

    # orchestration 
    def _match_many(self, records: list[CanonicalRecord]) -> list[MatchResult]:
        """Run match_record in parallel (the network call is in the judge)."""
        if self.judge is None:
            return [self.match_record(r) for r in records]
        with ThreadPoolExecutor(max_workers=LLM_MAX_WORKERS) as ex:
            return list(ex.map(self.match_record, records))

    def _can_upgrade(self, existing) -> bool:
        """A stored fuzzy/none result should be re-matched once the (better) LLM
        judge is available. id_join (exact) and confirmed (human) are never touched.
        """
        return self.judge is not None and (existing["method"] in ("fuzzy", "none", "", None))

    def run_crawl(self, records: list[CanonicalRecord], force: bool = False) -> dict:
        """Incremental update against the store. Returns a summary dict.

        force=True re-matches every non-confirmed record regardless of name_hash.
        Otherwise: new + name-changed records are matched, and fuzzy/none results
        are auto-upgraded when a judge is available.
        """
        shop = records[0].shop if records else ""
        run_seq = self.store.next_run(shop) if shop else 0
        to_match: list[CanonicalRecord] = []
        new_ids: list[str] = []
        summary = dict(total=len(records), run=run_seq, new=0, unchanged=0, changed=0,
                       upgraded=0, confirmed_kept=0, disappeared=0)
        seen = set()

        for rec in records:
            seen.add(rec.comp_id)
            existing = self.store.get(rec.shop, rec.comp_id)
            if existing is None:
                summary["new"] += 1
                new_ids.append(rec.comp_id)
                to_match.append(rec)
            elif existing["status"] == "confirmed":
                summary["confirmed_kept"] += 1
                self.store.touch(rec.shop, rec.comp_id, rec.price)
            elif existing["name_hash"] == rec.source_hash:
                if force:
                    summary["changed"] += 1
                    to_match.append(rec)
                elif self._can_upgrade(existing):
                    summary["upgraded"] += 1
                    to_match.append(rec)
                else:
                    summary["unchanged"] += 1
                    self.store.touch(rec.shop, rec.comp_id, rec.price)
            else:
                summary["changed"] += 1
                to_match.append(rec)

        for res in self._match_many(to_match):
            self.store.upsert(res)
        self.store.set_first_run(shop, new_ids, run_seq)   # mark this run's new products

        summary["disappeared"] = self.store.mark_missing(shop, seen)
        # tally outcomes from the freshly matched set
        for res in self._last_outcomes(to_match):
            summary[res] = summary.get(res, 0) + 1
        return summary

    def run_backlog(self, records: list[CanonicalRecord]) -> dict:
        """Re-match products currently in no_match / review against the live catalog."""
        if not records:
            return dict(reattempted=0)
        shop = records[0].shop
        backlog_ids = self.store.by_status(shop, ("no_match", "review"))
        todo = [r for r in records if r.comp_id in backlog_ids]
        changed = 0
        for res in self._match_many(todo):
            prev = self.store.get(res.shop, res.comp_id)
            if prev is None or prev["status"] != res.status or prev["product_id"] != res.product_id:
                changed += 1
            self.store.upsert(res)
        return dict(reattempted=len(todo), updated=changed)

    def _last_outcomes(self, records):
        # read back statuses we just wrote (small helper for the summary)
        out = []
        for r in records:
            row = self.store.get(r.shop, r.comp_id)
            if row:
                out.append(f"out_{row['status']}")
        return out
