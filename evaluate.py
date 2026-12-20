"""Offline evaluation using the TS table as ground truth.

The existing TS matching is an ID-join (supplier_product_id), so for any TS
crawl row we know the correct active product_id for free. That gives a labeled
set to measure (a) retriever recall@K and (b) - once a judge is wired - end-to-
end precision, before trusting the pipeline on the name-only shops.
"""
from __future__ import annotations
import pandas as pd

from .config import SHOP_CONFIGS
from .catalog import Catalog
from .normalize import n1


def ts_ground_truth(catalog: Catalog, ts_csv: str) -> list[tuple[str, str]]:
    """Return [(ts_name, true_product_id)] for TS rows whose code hits an active product."""
    cfg = SHOP_CONFIGS["ts"]
    df = pd.read_csv(ts_csv, sep=cfg.sep, dtype=str, engine="python", on_bad_lines="skip")
    pairs = []
    for _, row in df.iterrows():
        name = row.get(cfg.name_col)
        code = row.get(cfg.join_code_col)
        if not isinstance(name, str) or not isinstance(code, str):
            continue
        pid = catalog.supplier_index.get(n1(code)) or catalog.supplier_index.get(n1(code[2:]))
        if pid:
            pairs.append((name, pid))
    return pairs


def recall_at_k(catalog: Catalog, retriever, ts_csv: str, ks=(1, 5, 10, 20),
                sample: int = 300, seed: int = 1) -> dict:
    pairs = ts_ground_truth(catalog, ts_csv)
    s = pd.Series(range(len(pairs))).sample(min(sample, len(pairs)), random_state=seed)
    hits = {k: 0 for k in ks}
    n = 0
    for idx in s:
        name, truth = pairs[idx]
        cand_ids = [pid for pid, _ in retriever.top_k(name, "DE", max(ks))]
        for k in ks:
            if truth in cand_ids[:k]:
                hits[k] += 1
        n += 1
    return {"labeled_pairs": len(pairs), "sampled": n,
            **{f"recall@{k}": round(hits[k] / n, 3) for k in ks}}


def pipeline_precision(catalog: Catalog, retriever, judge, ts_csv: str,
                       sample: int = 150, seed: int = 1) -> dict:
    """Force the NAME path (retrieval + judge, no ID-join) on labeled TS rows and
    measure how trustworthy each bucket is. This is the reliability number for the
    name-only shops (SkyPoint, Ganymedes, tspez-residual). Needs OpenAI (judge).
    """
    from .config import (RETRIEVAL_TOP_K, LLM_AUTO_ACCEPT, LLM_REVIEW_MIN,
                         FUZZY_AUTO_ACCEPT, FUZZY_REVIEW_MIN)
    from .schema import CanonicalRecord
    from .normalize import extract_brand_from_name

    pairs = ts_ground_truth(catalog, ts_csv)
    s = pd.Series(range(len(pairs))).sample(min(sample, len(pairs)), random_state=seed)
    c = dict(auto=0, auto_correct=0, review=0, review_correct=0,
             no_match=0, no_match_had_answer=0)
    for idx in s:
        name, truth = pairs[idx]
        cands = retriever.top_k(name, "DE", RETRIEVAL_TOP_K)
        rec = CanonicalRecord(shop="ts", comp_id="eval", name=name,
                              brand=extract_brand_from_name(name, catalog.brand_surface),
                              lang="DE", price=None, currency="EUR")
        if judge is not None:
            pid, conf, _ = judge.judge(rec, cands)
            if pid is None:
                status = "no_match"
            elif conf >= LLM_AUTO_ACCEPT:
                status = "auto"
            elif conf >= LLM_REVIEW_MIN:
                status = "review"
            else:
                status, pid = "no_match", None
        else:
            pid, sc = (cands[0] if cands else (None, 0))
            status = ("auto" if sc >= FUZZY_AUTO_ACCEPT else
                      "review" if sc >= FUZZY_REVIEW_MIN else "no_match")
            if status == "no_match":
                pid = None
        correct = (pid == truth)
        if status == "auto":
            c["auto"] += 1
            c["auto_correct"] += correct
        elif status == "review":
            c["review"] += 1
            c["review_correct"] += correct
        else:
            c["no_match"] += 1
            c["no_match_had_answer"] += (truth in [p for p, _ in cands])
    n = int(s.shape[0])
    auto_prec = c["auto_correct"] / c["auto"] if c["auto"] else None
    return {
        "labeled_pairs": len(pairs), "sampled": n,
        "auto_n": c["auto"],
        "auto_precision": round(auto_prec, 3) if auto_prec is not None else None,
        "review_n": c["review"], "review_correct": c["review_correct"],
        "no_match_n": c["no_match"],
        "no_match_but_answer_in_candidates": c["no_match_had_answer"],
    }
