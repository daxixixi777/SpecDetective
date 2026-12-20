"""Tool 1: Molecular formula inference using msbuddy (MS/MS-only compatible, halogen=True)."""

from __future__ import annotations

from importlib.metadata import version
from src.utils.artifacts import digest, file_hash, read_cache, write_json
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from src.config import MSBUDDY_CACHE_DIR
from src.utils.chemistry import get_adduct_info, normalize_adduct, ppm_error, precursor_to_neutral_mass

_MSBUDDY_LOCK = threading.Lock()


def _cache_key(precursor_mz: float, adduct: str, peaks: List[List[float]], ppm: float, top_k: int) -> str:
    return digest({
        "engine": version("msbuddy"), "code": file_hash(Path(__file__)),
        "mz": float(precursor_mz), "adduct": normalize_adduct(adduct), "ppm": float(ppm),
        "ms2_ppm": max(float(ppm) * 1.5, 15.0), "top_k": top_k, "peaks": peaks,
    })


def _infer_with_msbuddy(
    precursor_mz: float,
    adduct: str,
    peaks: List[List[float]],
    ppm: float = 10.0,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """Run msbuddy in MS/MS-only mode with halogen=True enabled."""
    from msbuddy import Msbuddy, MsbuddyConfig
    from msbuddy.base import MetaFeature, Spectrum
    from msbuddy.load import get_data_files

    norm_adduct = normalize_adduct(adduct)
    _, polarity, _ = get_adduct_info(norm_adduct)
    charge = 1 if polarity == "POSITIVE" else -1

    mz_arr = np.array([float(p[0]) for p in peaks], dtype=np.float64)
    int_arr = np.array([float(p[1]) for p in peaks], dtype=np.float64)
    ms2_spec = Spectrum(mz_array=mz_arr, int_array=int_arr)

    config = MsbuddyConfig(
        # Explicit local paths suppress msbuddy's on-demand network downloads.
        data_files={name: str(info["path"]) for name, info in get_data_files().items()},
        ms_instr=None,  # An instrument preset would override both requested tolerances.
        ppm=True,
        ms1_tol=float(ppm),
        ms2_tol=max(float(ppm) * 1.5, 15.0),
        halogen=True,
        batch_size=1000,
        parallel=False,
        # Request a sentinel beyond the display limit even for the largest tool request.
        max_candidates=max(top_k + 1, 10),
    )

    if config.ms1_tol != ppm or config.ms2_tol != max(float(ppm) * 1.5, 15.0):
        raise RuntimeError("msbuddy changed explicit tolerances")
    feat = MetaFeature(
        identifier="query_0",
        mz=float(precursor_mz),
        charge=charge,
        adduct=norm_adduct,
        ms1=None,
        ms2=ms2_spec,
    )

    with _MSBUDDY_LOCK:
        engine = Msbuddy(config)
        engine.add_data([feat])
        engine.annotate_formula()
        data = engine.data

    if not data or not getattr(data[0], "candidate_formula_list", None):
        return []

    results: List[Dict[str, Any]] = []
    for rank, cand in enumerate(data[0].candidate_formula_list[:top_k], start=1):
        formula_obj = getattr(cand, "formula", None)
        formula_str = str(formula_obj) if formula_obj is not None else ""
        if not formula_str:
            continue
        fdr = getattr(cand, "estimated_fdr", None)
        score = getattr(cand, "normed_estimated_prob", None)
        if score is None:
            score = getattr(cand, "estimated_prob", None)
        if score is None:
            score = getattr(cand, "ms2_score", None)
        ms2_explained = getattr(cand, "ms2_explained_peak_num", None)
        if ms2_explained is None and hasattr(cand, "ms2_raw_explanation"):
            exp = getattr(cand, "ms2_raw_explanation", None)
            ms2_explained = len(exp) if exp is not None else None
        mass_err = ppm_error(precursor_to_neutral_mass(precursor_mz, norm_adduct), float(formula_obj.mass))
        results.append(
            {
                "rank": rank,
                "formula": formula_str,
                "probability": round(float(score), 4) if score is not None else None,
                "estimated_fdr": round(float(fdr), 4) if fdr is not None else None,
                "mass_error_ppm": round(mass_err, 4),
                "within_5ppm": abs(mass_err) <= 5.0,
                "alternatives_truncated": len(data[0].candidate_formula_list) > top_k,
                "ms2_explained_peaks": int(ms2_explained) if ms2_explained is not None else None,
            }
        )
    return results


def infer_molecular_formulas(
    precursor_mz: float,
    adduct: str,
    peaks: List[List[float]],
    ppm: float = 10.0,
    top_k: int = 5,
    pubchemlite_db: Any = None,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """
    Tool 1 entrypoint: infer top-k molecular formulas via msbuddy (halogen=True, MS/MS-only).
    Also appends formula distribution from PubChemLite exact mass window as cross-check context.
    """
    norm_adduct = normalize_adduct(adduct)
    neutral_mass = precursor_to_neutral_mass(precursor_mz, norm_adduct)
    key = _cache_key(precursor_mz, norm_adduct, peaks, ppm, top_k)
    cache_file = MSBUDDY_CACHE_DIR / f"{key}.json"

    msbuddy_formulas: List[Dict[str, Any]] = []
    engine_status = "ok"

    cached = read_cache(cache_file) if use_cache else None
    if cached and cached.get("status") in ("ok", "msbuddy_empty") and "formulas" in cached:
        msbuddy_formulas = cached.get("formulas", [])
        engine_status = cached.get("status", "cached")
    else:
        try:
            msbuddy_formulas = _infer_with_msbuddy(
                precursor_mz=precursor_mz,
                adduct=norm_adduct,
                peaks=peaks,
                ppm=ppm,
                top_k=top_k,
            )
            if not msbuddy_formulas:
                engine_status = "msbuddy_empty"
        except Exception as exc:
            engine_status = f"msbuddy_error: {type(exc).__name__}: {exc}"
            msbuddy_formulas = []

        if use_cache and engine_status in ("ok", "msbuddy_empty"):
            write_json(cache_file, {"status": engine_status, "formulas": msbuddy_formulas})

    # Cross-check with exact-mass formulas present in PubChemLite (helpful when MS1 isotopes are missing)
    db_formulas_summary: List[Dict[str, Any]] = []
    db_truncated = False
    if pubchemlite_db is not None:
        cands = pubchemlite_db.search_candidates(neutral_mass=neutral_mass, ppm=min(ppm, 10.0), max_candidates=500)
        f_counts: Dict[str, Dict[str, Any]] = {}
        for c in cands:
            f = c["MolecularFormula"]
            if f not in f_counts:
                f_counts[f] = {
                    "formula": f,
                    "candidate_count": 0,
                    "min_abs_ppm": abs(ppm_error(neutral_mass, c["MonoisotopicMass"])),
                }
            f_counts[f]["candidate_count"] += 1
            f_counts[f]["min_abs_ppm"] = min(
                f_counts[f]["min_abs_ppm"], abs(ppm_error(neutral_mass, c["MonoisotopicMass"]))
            )
        db_truncated = len(cands) >= 500 or len(f_counts) > top_k
        db_formulas_summary = sorted(
            f_counts.values(),
            key=lambda x: (x["min_abs_ppm"], -x["candidate_count"], x["formula"]),
        )[:top_k]
        for item in db_formulas_summary:
            item["min_abs_ppm"] = round(item["min_abs_ppm"], 2)

    return {
        "tool": "infer_molecular_formulas",
        "precursor_mz": round(float(precursor_mz), 5),
        "adduct": norm_adduct,
        "neutral_mass": round(neutral_mass, 5),
        "ms1_isotope_available": False,
        "halogen_enabled": True,
        "engine_status": engine_status,
        "ms1_tol_ppm": ppm,
        "ms2_tol_ppm": max(float(ppm) * 1.5, 15.0),
        "msbuddy_top_formulas": msbuddy_formulas[:top_k],
        "pubchemlite_mass_matched_formulas": db_formulas_summary,
        "pubchemlite_summary_truncated": db_truncated,
        "note": (
            "MS1 isotope pattern is unavailable in MS/MS-only query; consider top-3 formulas "
            "or search PubChemLite directly by ±5 ppm exact mass window to prevent formula cascade errors."
        ),
    }
