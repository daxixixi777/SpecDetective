"""Quantitative evaluation metrics and automated poster case-study extraction."""

from __future__ import annotations

import json
from src.records import is_success
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.utils.chemistry import extract_inchikey14


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def find_truth_rank(record: Dict[str, Any]) -> Optional[int]:
    """Return 1-based rank of ground-truth InChIKey-14 in top5_candidates (None if absent)."""
    if not is_success(record) or (record.get("hallucination_audit") or {}).get("has_hallucination"):
        return None
    truth_ik14 = extract_inchikey14(record.get("ground_truth", {}).get("inchikey14", ""))
    if not truth_ik14:
        return None
    top5 = record.get("prediction", {}).get("top5_candidates") or []
    for idx, cand in enumerate(top5[:5], start=1):
        if cand.get("rank", idx) != idx or cand.get("grounded_in_tools") is False or cand.get("chemically_supported") is False:
            continue
        pred_ik14 = extract_inchikey14(cand.get("inchikey14", ""))
        if pred_ik14 and pred_ik14 == truth_ik14:
            return idx
    return None


def evaluate_method(records: List[Dict[str, Any]], planned: Optional[List[dict]] = None) -> Dict[str, Any]:
    """Report completion for all inputs, analytical outcomes only for valid records."""
    planned = records if planned is None else planned
    ids = [r["peak_id"] for r in records]
    if len(set(ids)) != len(ids) or len({r.get("mode") for r in records}) > 1:
        raise ValueError("Duplicate peak IDs or mixed methods")
    target = {r["peak_id"]: r for r in planned}
    if len(target) != len(planned) or any(pid not in target for pid in ids):
        raise ValueError("Mismatched planned sample set")
    for rec in records:
        peak = target[rec["peak_id"]]
        if peak.get("split") != rec.get("split") or ("inchikey14" in peak and
                peak["inchikey14"] != rec["ground_truth"]["inchikey14"]) or (
                peak.get("inchikey") and rec["ground_truth"].get("inchikey") and
                peak["inchikey"] != rec["ground_truth"]["inchikey"]):
            raise ValueError("Benchmark label mismatch")
    mode = records[0].get("mode") if records else None
    baseline = mode in ("C2", "C3")
    completed = [r for r in records if is_success(r)]
    in_db = [r for r in completed if r.get("split", "in_db") == "in_db"]
    out_db = [r for r in completed if r.get("split") == "out_db"]
    n_out = sum(p.get("split") == "out_db" for p in planned)
    coverage = {"planned": len(planned), "completed": len(completed), "failed": len(records) - len(completed),
                "missing": len(planned) - len(records)}

    def rate(n, d):
        return round(n / d, 4) if d else None

    def _agg_accuracy(subset: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(subset)
        if n == 0:
            return {"n": 0, "top1": None, "top3": None, "top5": None, "mrr": None, "mrr_at_5": None, "mean_hit_rank": None}
        top1 = top3 = top5 = 0
        rr_sum = 0.0
        hit_ranks: List[int] = []
        for rec in subset:
            rk = find_truth_rank(rec)
            if rk is not None:
                hit_ranks.append(rk)
                rr_sum += 1.0 / rk
                if rk <= 1:
                    top1 += 1
                if rk <= 3:
                    top3 += 1
                if rk <= 5:
                    top5 += 1
        return {
            "n": n,
            "top1": round(top1 / n, 4),
            "top3": round(top3 / n, 4),
            "top5": round(top5 / n, 4),
            "mrr": round(rr_sum / n, 4),
            "mrr_at_5": round(rr_sum / n, 4),
            "mean_hit_rank": round(sum(hit_ranks) / len(hit_ranks), 2) if hit_ranks else None,
        }

    in_acc = _agg_accuracy(in_db)
    # An exact key measures database representation concordance, not stereochemical proof.
    full_key_rows = [r for r in in_db if r["ground_truth"].get("inchikey")]
    exact_hits = 0
    comparable = 0
    for rec in full_key_rows:
        picks = rec["prediction"]["top5_candidates"]
        if picks and picks[0].get("inchikey"):
            comparable += 1
            if find_truth_rank(rec) == 1 and picks[0]["inchikey"] == rec["ground_truth"]["inchikey"]:
                exact_hits += 1
    assignments = [r for r in in_db if r["prediction"]["top5_candidates"]]
    high_conf = [r for r in assignments if r["prediction"].get("schymanski_level") == "Level 2b"]
    screening = {
        "connectivity_unit": "InChIKey-14",
        "in_db_with_candidates": len(assignments),
        "in_db_structure_abstention_rate": None if baseline else rate(len(in_db) - len(assignments), len(in_db)),
        "in_db_top1_given_candidates": rate(sum(find_truth_rank(r) == 1 for r in assignments), len(assignments)),
        "in_db_level2b_count": len(high_conf),
        "in_db_error_given_level2b": rate(sum(find_truth_rank(r) != 1 for r in high_conf), len(high_conf)),
        "full_key_truth_count": len(full_key_rows),
        "full_key_comparable_top1": comparable,
        "full_key_agreement_given_comparable": rate(exact_hits, comparable),
        "full_key_top1_all_valid": (rate(exact_hits, len(full_key_rows))
                                    if comparable == len(assignments) and len(full_key_rows) == len(in_db)
                                    and mode != "C1" else None),
    }
    if mode in ("A1", "A2", "A3"):
        def proposed_high(subset):
            return [r for r in subset if r["prediction"].get("evidence_audit", {}).get("proposed_level") == "Level 2b"]
        proposed = proposed_high(in_db)
        outside_high = proposed_high(out_db)
        screening.update(
            proposed_level2b_in_db=len(proposed),
            proposed_level2b_in_db_error=rate(sum(find_truth_rank(r) != 1 for r in proposed), len(proposed)),
            proposed_level2b_out_db=len(outside_high),
            proposed_level2b_out_db_rate=rate(len(outside_high), len(out_db)),
            review_required=sum(bool(r["prediction"].get("evidence_audit", {}).get("review_required"))
                                for r in completed),
        )

    # Include rejected and subsequently repaired attempts in provenance violations.
    attempts = [[a for a in r.get("submission_attempts", []) if "candidate_count" in a] for r in records]
    attempted = [group for group in attempts if group]
    n_bad_peaks = sum(any(a.get("violations") for a in group) for group in attempted)
    n_bad_items = sum(len(a.get("violations", [])) for group in attempted for a in group)
    n_items = sum(a["candidate_count"] for group in attempted for a in group)
    hall_rate = rate(n_bad_peaks, len(attempted))
    provenance = {"submitted_peaks": len(attempted), "violating_peaks": n_bad_peaks,
                  "submitted_candidates": n_items, "violating_candidates": n_bad_items,
                  "invalid_candidate_rate": rate(n_bad_items, n_items)}
    guesses = [c for r in completed for c in r["prediction"]["top5_candidates"]] if mode == "C1" else []
    c1_errors = sum(not g["chemically_supported"] for g in guesses)

    # Schymanski confidence calibration on in-DB peaks
    cal_buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in ([] if baseline else in_db):
        lvl = str(r.get("prediction", {}).get("schymanski_level", "Unassigned"))
        cal_buckets[lvl].append(r)

    calibration: Dict[str, Any] = {}
    for lvl in ("Level 2b", "Level 3", "Level 4", "Level 5", "Unassigned"):
        if lvl in cal_buckets:
            calibration[lvl] = _agg_accuracy(cal_buckets[lvl])

    out_summary = {"planned": n_out, "n": len(out_db), "rejected": None,
                   "rejection_rate_level4_5": None, "rejection_rate_all_planned": None,
                   "false_high_confidence_rate_level2b": None}
    if baseline:
        no_hits = sum(r["telemetry"].get("status") == "no_candidates" for r in out_db)
        out_summary.update(no_candidates=no_hits, no_candidate_rate=rate(no_hits, len(out_db)))
    else:
        counts = defaultdict(int)
        for rec in out_db:
            counts[rec["prediction"]["schymanski_level"]] += 1
        rejected = counts.get("Level 4", 0) + counts.get("Level 5", 0)
        out_summary.update(rejected=rejected, level_distribution=dict(counts),
                           rejection_rate_level4_5=rate(rejected, len(out_db)),
                           rejection_rate_all_planned=rate(rejected, n_out),
                           false_high_confidence_rate_level2b=rate(counts.get("Level 2b", 0), len(out_db)))

    # Category & polarity breakdown (in-DB)
    by_cat_buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_pol_buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in in_db:
        by_cat_buckets[str(r.get("category", "Other"))].append(r)
        by_pol_buckets[str(r.get("ion_mode", "UNKNOWN"))].append(r)

    by_category = {k: _agg_accuracy(v) for k, v in sorted(by_cat_buckets.items())}
    by_polarity = {k: _agg_accuracy(v) for k, v in sorted(by_pol_buckets.items())}

    # Telemetry / efficiency
    tels = [r.get("telemetry", {}) for r in records if r.get("telemetry")]
    efficiency = {
        "avg_tool_calls": round(sum(t.get("tool_calls", 0) for t in tels) / len(tels), 2) if tels else 0.0,
        "avg_api_calls": round(sum(t.get("api_calls", 0) for t in tels) / len(tels), 2) if tels else 0.0,
        "avg_elapsed_sec": round(sum(t.get("elapsed_sec", 0.0) for t in tels) / len(tels), 2) if tels else 0.0,
        "avg_total_tokens": round(sum(t.get("total_tokens", 0) for t in tels) / len(tels), 1) if tels else 0.0,
        "total_tokens_sum": sum(t.get("total_tokens", 0) for t in tels),
        "error_count": coverage["failed"],
    }

    return {
        "total_records": len(records),
        "coverage": coverage,
        "candidate_provenance": provenance if mode in ("A1", "A2", "A3") else None,
        "c1_chemical_check": {"candidates": len(guesses), "unsupported": c1_errors,
                              "unsupported_rate": rate(c1_errors, len(guesses))} if mode == "C1" else None,
        "top_score_ties": sum(r.get("top_tie_size", 1) > 1 for r in in_db) if baseline else None,
        "in_db_accuracy": in_acc,
        "screening_diagnostics": screening,
        "hallucination_rate": hall_rate,
        "schymanski_calibration_in_db": calibration,
        "out_db_rejection": out_summary,
        "by_category_in_db": by_category,
        "by_polarity_in_db": by_polarity,
        "efficiency": efficiency,
    }


def extract_poster_cases(
    a1_records: List[Dict[str, Any]],
    c3_records: List[Dict[str, Any]],
) -> Dict[str, List[Dict[str, Any]]]:
    """Automatically surface the highest-value real cases for poster visual storytelling."""
    c3_by_id = {r["peak_id"]: r for r in c3_records if is_success(r)}
    if len(c3_by_id) != sum(is_success(r) for r in c3_records):
        raise ValueError("Duplicate C3 results in paired analysis")

    a1_beats_c3: List[Dict[str, Any]] = []
    honest_level3: List[Dict[str, Any]] = []
    out_db_rejected: List[Dict[str, Any]] = []
    a1_failures: List[Dict[str, Any]] = []

    for rec in a1_records:
        if not is_success(rec):
            continue
        pid = rec["peak_id"]
        split = rec.get("split", "in_db")
        lvl = rec.get("prediction", {}).get("schymanski_level", "")
        a1_rank = find_truth_rank(rec)
        c3_rec = c3_by_id.get(pid)
        if c3_rec and (c3_rec["ground_truth"]["inchikey14"] != rec["ground_truth"]["inchikey14"]
                       or c3_rec["split"] != split):
            raise ValueError("Mismatched truth in paired analysis")
        c3_rank = find_truth_rank(c3_rec) if c3_rec else None

        if split == "in_db":
            if c3_rec and a1_rank == 1 and (c3_rank is None or c3_rank > 1):
                a1_beats_c3.append(
                    {
                        "peak_id": pid,
                        "category": rec.get("category"),
                        "ground_truth": rec.get("ground_truth"),
                        "a1_rank": a1_rank,
                        "c3_rank": c3_rank,
                        "c3_top1": (c3_rec.get("prediction", {}).get("top5_candidates") or [{}])[0] if c3_rec else {},
                        "a1_level": lvl,
                        "a1_evidence_chain": rec.get("prediction", {}).get("evidence_chain"),
                        "a1_reasoning": rec.get("prediction", {}).get("reasoning"),
                        "tool_trace": rec.get("tool_trace", []),
                    }
                )
            elif lvl == "Level 3" and a1_rank is not None and a1_rank <= 5:
                honest_level3.append(
                    {
                        "peak_id": pid,
                        "category": rec.get("category"),
                        "ground_truth": rec.get("ground_truth"),
                        "a1_rank": a1_rank,
                        "a1_top5": rec.get("prediction", {}).get("top5_candidates", [])[:3],
                        "a1_reasoning": rec.get("prediction", {}).get("reasoning"),
                    }
                )
            elif a1_rank != 1:
                a1_failures.append(
                    {
                        "peak_id": pid,
                        "category": rec.get("category"),
                        "ground_truth": rec.get("ground_truth"),
                        "a1_rank": a1_rank,
                        "c3_rank": c3_rank,
                        "a1_level": lvl,
                        "a1_top1": (rec.get("prediction", {}).get("top5_candidates") or [{}])[0],
                        "a1_reasoning": rec.get("prediction", {}).get("reasoning"),
                    }
                )
        elif split == "out_db" and lvl in ("Level 4", "Level 5"):
            out_db_rejected.append(
                {
                    "peak_id": pid,
                    "ground_truth": rec.get("ground_truth"),
                    "a1_level": lvl,
                    "a1_evidence_chain": rec.get("prediction", {}).get("evidence_chain"),
                    "a1_reasoning": rec.get("prediction", {}).get("reasoning"),
                    "tool_trace": rec.get("tool_trace", []),
                }
            )

    return {
        "a1_beats_c3": a1_beats_c3[:10],
        "level3_top5_hits": honest_level3[:10],
        "out_db_rejection": out_db_rejected[:10],
        "a1_failure_analysis": a1_failures[:10],
    }
