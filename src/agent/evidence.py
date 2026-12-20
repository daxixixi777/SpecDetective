"""Check claims against returned evidence. No sample labels or external requests."""
from __future__ import annotations

from src.agent.submission import AgentAnswer


def _check_formula(formula: str, trace: list[dict]) -> dict:
    # A top-1 request or a formula-filtered search cannot establish uniqueness.
    observed = set()
    qualifying = []
    for entry in trace:
        data = entry["result"]
        if entry["tool"] != "infer_molecular_formulas" or data.get("engine_status") != "ok":
            continue
        tol = data["ms1_tol_ppm"]
        if tol < 5:
            continue
        for row in data["msbuddy_top_formulas"]:
            if row.get("within_5ppm"):
                observed.add(row["formula"])
                if (row["formula"] == formula and (row.get("ms2_explained_peaks") or 0) > 0
                        and not row.get("alternatives_truncated", True)
                        and not data.get("pubchemlite_summary_truncated", True)):
                    qualifying.append(row)
        observed.update(r["formula"] for r in data["pubchemlite_mass_matched_formulas"]
                        if r["min_abs_ppm"] <= 5)
    if not qualifying or observed != {formula}:
        raise ValueError("Level 4 needs an untruncated, unique msbuddy formula within 5 ppm, "
                         "MS/MS support and no conflicting mass formula. Otherwise use Level 5.")
    return {"formula_source": "msbuddy", "mass_error_ppm": qualifying[0]["mass_error_ppm"],
            "formula_scope": "tested formulas within 5 ppm; no isotope confirmation"}


def check_evidence(answer: AgentAnswer, candidates: list[dict], trace: list[dict]) -> dict:
    """Local minimum requirements for the agent, not independent validation of its interpretation."""
    level = answer.schymanski_level
    cited = answer.diagnostic_peak_ids
    if level != "Level 2b" and cited:
        raise ValueError("Only Level 2b takes diagnostic_peak_ids")
    if level == "Level 4":
        return _check_formula(answer.predicted_formula, trace)
    if not candidates:
        return {"structure_support": "abstained"}
    first = candidates[0]["identifier"]
    calls = [(i, step["result"]) for i, step in enumerate(trace, 1)
             if step["tool"] == "run_metfrag_scoring" and step["result"].get("status") == "ok"]
    for i, result in reversed(calls):
        by_id = {row["identifier"]: row for row in result["top_candidates"]}
        if first not in by_id:
            continue
        hit = by_id[first]
        report = {"metfrag_call": i, "first_cid": first, "compared_cids": list(by_id),
                  "matched_peak_count": hit.get("matched_peak_count"),
                  "explained_intensity_fraction": hit.get("explained_intensity_fraction"),
                  "structure_support": hit.get("peak_evidence_status", "unavailable")}
        if hit.get("matched_peak_count") == 0:
            report["structure_support"] = "no_assigned_fragments"
        if level == "Level 3":
            return report
        if (result.get("formula_filter") or result.get("candidate_pool_truncated")
                or result.get("top_candidates_truncated") or result.get("prefiltered_identifiers")
                or result.get("ppm", 0) < 5 or len(by_id) < 2
                or not result["fragment_comparison"]["complete"]
                or not all(c["identifier"] in by_id for c in candidates)):
            continue
        if not cited or len(set(cited)) != len(cited) or not set(cited) <= set(hit.get("exclusive_peak_ids") or []):
            raise ValueError("Level 2b needs observed exclusive_peak_ids for the first CID. "
                             "Use Level 3 if alternatives cannot be excluded.")
        peaks = result["fragment_comparison"]["peaks"]
        return {**report, "cited_peaks": {k: peaks[k] for k in cited},
                "scope": "Exclusive among compared predictions only. Chemical specificity requires review."}
    if level == "Level 2b":
        raise ValueError("Level 2b needs a complete, unfiltered MetFrag comparison at >=5 ppm "
                         "covering all submitted candidates and at least one competitor. Otherwise use Level 3.")
    return {"structure_support": "no_peak_comparison", "first_cid": first}
