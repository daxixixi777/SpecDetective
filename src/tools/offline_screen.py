"""Deterministic suspect screening. Scores rank candidates and never confirm identity."""
from __future__ import annotations

from src.config import DEFAULT_MASS_TOL_PPM
from src.tools.metfrag_tool import compare_fragment_evidence, dedup_by_inchikey14, run_metfrag_scoring
from src.tools.pubchemlite_db import PubChemLiteDB
from src.utils.chemistry import precursor_to_neutral_mass
from src.utils.routing import require_precursor, validate_hrms_peak


def screen_exact_mass(mz: float, adduct: str, db: PubChemLiteDB) -> dict:
    """Only for measured accurate mass, never for a nominal SIM or Q1 channel."""
    species, _ = require_precursor(mz, adduct)
    neutral = precursor_to_neutral_mass(mz, species)
    limit = 50
    rows = db.search_candidates(neutral_mass=neutral, ppm=DEFAULT_MASS_TOL_PPM, max_candidates=limit + 1)
    return {
        "route": "hrms-ms1", "status": "mass_candidates" if rows else "no_candidates",
        "mz": mz, "adduct": species, "neutral_mass_da": neutral, "ppm": DEFAULT_MASS_TOL_PPM,
        "truncated": len(rows) > limit, "schymanski_level": None,
        "candidates": [
            {"identifier": r["Identifier"], "name": r["CompoundName"], "formula": r["MolecularFormula"],
             "inchikey": r["InChIKey"], "mass_error_ppm": r["mass_error_ppm"]}
            for r in rows[:limit]
        ],
        "note": "仅按实测准确质量和指定加合物筛选，未验证分子式或结构。按绝对质量差排序，同质量候选不能据此区分。",
    }


def screen_hrms(peak: dict, db: PubChemLiteDB) -> dict:
    """Rerank the frozen C3 shortlist without reading labels or calling a model."""
    validate_hrms_peak(peak)
    raw = run_metfrag_scoring(db=db, precursor_mz=peak["precursor_mz"], adduct=peak["adduct"],
                              peaks=peak["peaks"], ppm=DEFAULT_MASS_TOL_PPM)
    if raw.get("error") or raw.get("status") not in {"ok", "no_candidates"}:
        raise RuntimeError(raw.get("error") or "MetFrag did not return a valid result")
    ranked = dedup_by_inchikey14(raw["scored_candidates"], "c3_score")
    if not ranked and raw["status"] == "ok":
        raise RuntimeError("MetFrag returned no scored candidates")
    view = compare_fragment_evidence(raw, ranked[:5])
    shortlist = []
    fields = ("identifier", "inchikey", "inchikey14", "name", "formula", "smiles",
              "mass_error_ppm", "fragmenter_score", "explained_peaks", "peaks_used")
    for i, candidate in enumerate(ranked[:5], 1):
        item = {k: candidate[k] for k in fields}
        shortlist.append({**item, **view["by_cid"][candidate["identifier"]], "c3_rank": i,
                          "c3_score": round(candidate["c3_score"], 6)})
    first_supported = next((i for i, c in enumerate(shortlist) if c["explained_peaks"] > 0), None)
    if first_supported:
        shortlist.insert(0, shortlist.pop(first_supported))
    for i, item in enumerate(shortlist, 1):
        item["rank"] = i
    return {
        "route": "hrms-msms", "precursor_mz": peak["precursor_mz"], "adduct": peak["adduct"],
        "status": ("no_candidates" if not ranked else
                   "no_fragment_support" if first_supported is None else "tentative_candidates"),
        "ppm": DEFAULT_MASS_TOL_PPM, "schymanski_level": None,
        "reranked_zero_support": bool(first_supported), "unique_scored_connectivities": len(ranked),
        "candidate_pool_truncated": raw.get("candidate_pool_truncated", len(raw["scored_candidates"]) >= 300),
        "prefiltered_identifiers": raw.get("prefiltered_identifiers", []),
        "candidates": shortlist, "fragment_comparison": view.get("fragment_comparison"),
        "note": "离线疑似筛查。C3 前五名中，若首位未解释任何峰，优先展示首个能解释峰的候选。得分不是概率，碎片差异只针对当前比较集合。无候选或无碎片支持均不表示样品中不存在污染物。",
    }
