"""Tool 3: MetFrag 2.6.x CLI wrapper with micro-CSV acceleration, local caching, and C2/C3 scoring."""

from __future__ import annotations

import csv
import math
import re
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config import (
    DEFAULT_FRAG_ABS_DA,
    DEFAULT_FRAG_REL_PPM,
    DEFAULT_MASS_TOL_PPM,
    JAVA_EXE,
    METFRAG_CACHE_DIR,
    METFRAG_JAR,
    METFRAG_TOP_K_FOR_AGENT,
)
from src.tools.pubchemlite_db import PubChemLiteDB
from src.utils.artifacts import digest, file_hash, read_cache, write_json
from src.utils.chemistry import get_adduct_info, normalize_adduct, precursor_to_neutral_mass


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        if val in (None, "", "NA", "NaN"):
            return default
        return float(val)
    except (ValueError, TypeError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        if val in (None, "", "NA", "NaN"):
            return default
        return int(float(val))
    except (ValueError, TypeError):
        return default


def _metfrag_cache_key(
    precursor_mz: float,
    adduct: str,
    peaks: List[List[float]],
    ppm: float,
    formula: Optional[str],
    frag_abs_da: float,
    frag_rel_ppm: float,
    max_candidates: int,
    db_path: Path,
) -> str:
    return digest({
        "schema": "metfrag-v3-fragments", "jar": file_hash(METFRAG_JAR), "db": file_hash(db_path),
        "code": file_hash(Path(__file__)), "search": file_hash(Path(__file__).with_name("pubchemlite_db.py")),
        "chemistry": file_hash(Path(__file__).parents[1] / "utils" / "chemistry.py"),
        "mz": float(precursor_mz), "adduct": normalize_adduct(adduct), "peaks": peaks,
        "ppm": float(ppm), "formula": (formula or "").strip(), "max_candidates": max_candidates,
        "frag_abs_da": frag_abs_da, "frag_rel_ppm": frag_rel_ppm,
    })


def _write_peak_list(peaks: List[List[float]], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for mz, intensity in peaks:
            if intensity > 0:
                fh.write(f"{float(mz):.6f}\t{float(intensity):.4f}\n")


def _compute_normalized_scores(scored_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Attach deterministic C2 (FragmenterScore only) and C3 (MetFrag + PubChemLite equal-weight)
    scores across the candidate pool, following Schymanski et al. (2021).
    """
    if not scored_rows:
        return []
    max_frag = max((r["fragmenter_score"] for r in scored_rows), default=0.0)
    max_pm = max((r["pubmed_count"] for r in scored_rows), default=0)
    max_pat = max((r["patent_count"] for r in scored_rows), default=0)
    max_anno = max((r["anno_type_count"] for r in scored_rows), default=0)

    for r in scored_rows:
        f_norm = (r["fragmenter_score"] / max_frag) if max_frag > 0 else 0.0
        pm_norm = (r["pubmed_count"] / max_pm) if max_pm > 0 else 0.0
        pat_norm = (r["patent_count"] / max_pat) if max_pat > 0 else 0.0
        anno_norm = (r["anno_type_count"] / max_anno) if max_anno > 0 else 0.0

        r["c2_score"] = f_norm
        # Schymanski (2021) equal-weight PubChemLite scoring: Fragmenter + PubMed + Patent + AnnoTypeCount
        r["c3_score"] = (f_norm + pm_norm + pat_norm + anno_norm) / 4.0
    return scored_rows


def _run_metfrag_cli_on_candidates(
    candidates: List[Dict[str, Any]],
    precursor_mz: float,
    adduct: str,
    peaks: List[List[float]],
    ppm: float,
    frag_abs_da: float,
    frag_rel_ppm: float,
    timeout_sec: int = 90,
) -> tuple[dict, list[str]]:
    """Invoke MetFragCommandLine-2.6.x.jar on a small temporary micro-CSV of candidates."""
    if not METFRAG_JAR.exists():
        raise FileNotFoundError(f"MetFrag jar not found: {METFRAG_JAR}")

    norm_adduct = normalize_adduct(adduct)
    _, polarity, mf_ion_mode = get_adduct_info(norm_adduct)
    neutral_mass = precursor_to_neutral_mass(precursor_mz, norm_adduct)
    is_pos = "True" if polarity == "POSITIVE" else "False"

    with tempfile.TemporaryDirectory(prefix="metfrag_") as tmp:
        tmp_dir = Path(tmp)
        sub_csv = tmp_dir / "sub_candidates.csv"
        peak_file = tmp_dir / "peaks.txt"
        param_file = tmp_dir / "params.txt"

        PubChemLiteDB.write_micro_csv(candidates, sub_csv)
        _write_peak_list(peaks, peak_file)

        # Slightly widen MetFrag DB mass filter so all micro-CSV rows get scored without rounding drop
        db_ppm = max(float(ppm) * 2.5, 15.0)
        params = [
            f"PeakListPath = {peak_file}",
            "MetFragDatabaseType = LocalCSV",
            f"LocalDatabasePath = {sub_csv}",
            "MetFragCandidateWriter = CSV",
            "SampleName = metfrag_out",
            f"ResultsPath = {tmp_dir}",
            f"IsPositiveIonMode = {is_pos}",
            f"PrecursorIonMode = {mf_ion_mode}",
            f"NeutralPrecursorMass = {neutral_mass:.6f}",
            f"DatabaseSearchRelativeMassDeviation = {db_ppm:.2f}",
            f"FragmentPeakMatchAbsoluteMassDeviation = {frag_abs_da:.5f}",
            f"FragmentPeakMatchRelativeMassDeviation = {frag_rel_ppm:.2f}",
            "MetFragScoreTypes = FragmenterScore",
            "MetFragScoreWeights = 1.0",
            "MaximumTreeDepth = 2",
            "NumberThreads = 2",
        ]
        param_file.write_text("\n".join(params) + "\n", encoding="utf-8")

        cmd = [JAVA_EXE, "-Xmx4G", "-jar", str(METFRAG_JAR), str(param_file)]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            encoding="utf-8",
            errors="replace",
        )

        if proc.returncode:
            raise RuntimeError(f"MetFrag exited with status {proc.returncode}: {proc.stderr[-300:]}")
        out_csv = tmp_dir / "metfrag_out.csv"
        if not out_csv.exists():
            # Fallback glob in case MetFrag names output slightly differently
            csvs = [p for p in tmp_dir.glob("*.csv") if p.name != "sub_candidates.csv"]
            if csvs:
                out_csv = csvs[0]
            else:
                raise RuntimeError(
                    f"MetFrag produced no output CSV (rc={proc.returncode}). "
                    f"STDERR: {proc.stderr[-500:]} STDOUT: {proc.stdout[-500:]}"
                )

        parsed: Dict[str, Dict[str, Any]] = {}
        with open(out_csv, "r", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                cid = str(row.get("Identifier", "")).strip()
                if not cid or cid in parsed:
                    raise ValueError("Missing or duplicate MetFrag CID")
                score = float(row["FragmenterScore"])
                explained = int(row["NoExplPeaks"])
                if not math.isfinite(score) or score < 0 or explained < 0:
                    raise ValueError("Invalid MetFrag score or peak count")
                parsed[cid] = {
                    "fragmenter_score": score,
                    "explained_peaks": explained,
                    "peaks_used": _safe_int(row.get("NumberPeaksUsed")),
                    "explained_peak_list": (row.get("ExplPeaks") or "").strip(),
                    "explained_peak_formulas": (row.get("FormulasOfExplPeaks") or "").strip(),
                }
        expected = {c["Identifier"] for c in candidates}
        missing = sorted(expected - parsed.keys())
        if not parsed or parsed.keys() - expected:
            raise ValueError("MetFrag returned no scored candidates or unexpected CIDs")
        if missing:
            discarded = re.search(r"(\d+) candidate\(s\) were discarded before processing due to pre-filtering", proc.stdout)
            if not discarded or int(discarded[1]) != len(missing):
                raise ValueError(f"Unexplained missing MetFrag CIDs: {missing}")
        return parsed, missing


def run_metfrag_scoring(
    db: PubChemLiteDB,
    precursor_mz: float,
    adduct: str,
    peaks: List[List[float]],
    ppm: float = DEFAULT_MASS_TOL_PPM,
    formula: Optional[str] = None,
    frag_abs_da: float = DEFAULT_FRAG_ABS_DA,
    frag_rel_ppm: float = DEFAULT_FRAG_REL_PPM,
    max_candidates: int = 300,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """
    Score PubChemLite candidates using MetFrag CLI (micro-CSV + disk cache).
    Returns full scored candidate list (sorted by FragmenterScore desc) and metadata.
    """
    norm_adduct = normalize_adduct(adduct)
    neutral_mass = precursor_to_neutral_mass(precursor_mz, norm_adduct)
    if use_cache:
        key = _metfrag_cache_key(precursor_mz, norm_adduct, peaks, ppm, formula,
                                 frag_abs_da, frag_rel_ppm, max_candidates, db.sqlite_path)
        cache_file = METFRAG_CACHE_DIR / f"{key}.json"
        cached = read_cache(cache_file)
        if (cached and cached.get("status") in ("ok", "no_candidates")
                and "scored_candidates" in cached and "candidate_pool_truncated" in cached
                and (cached["status"] == "no_candidates" or "input_peaks" in cached)):
            return cached

    candidates = db.search_candidates(
        neutral_mass=neutral_mass,
        ppm=ppm,
        formula=formula,
        max_candidates=max_candidates,
    )

    if not candidates:
        result = {
            "tool": "run_metfrag_scoring",
            "status": "no_candidates",
            "precursor_mz": round(float(precursor_mz), 5),
            "adduct": norm_adduct,
            "neutral_mass": round(neutral_mass, 5),
            "ppm": ppm,
            "formula_filter": formula,
            "total_candidates": 0,
            "candidate_pool_truncated": False,
            "scored_candidates": [],
        }
        if use_cache:
            write_json(cache_file, result)
        return result

    try:
        mf_scores, prefiltered = _run_metfrag_cli_on_candidates(
            candidates=candidates,
            precursor_mz=precursor_mz,
            adduct=norm_adduct,
            peaks=peaks,
            ppm=ppm,
            frag_abs_da=frag_abs_da,
            frag_rel_ppm=frag_rel_ppm,
        )
        if not mf_scores or set(mf_scores) | set(prefiltered) != {c["Identifier"] for c in candidates}:
            raise ValueError("Incomplete MetFrag candidate accounting")
    except Exception as exc:
        return {"tool": "run_metfrag_scoring", "status": "metfrag_error",
                "error": f"{type(exc).__name__}: {exc}", "total_candidates": len(candidates),
                "candidate_pool_truncated": len(candidates) >= max_candidates,
                "scored_candidates": [], "precursor_mz": precursor_mz, "adduct": norm_adduct,
                "ppm": ppm, "formula_filter": formula}

    merged: List[Dict[str, Any]] = []
    for c in candidates:
        cid = c["Identifier"]
        if cid in prefiltered:
            continue
        mf = mf_scores[cid]
        merged.append(
            {
                "identifier": cid,
                "inchikey14": c["FirstBlock"],
                "inchikey": c["InChIKey"],
                "name": c["CompoundName"],
                "formula": c["MolecularFormula"],
                "smiles": c["SMILES"],
                "monoisotopic_mass": round(float(c["MonoisotopicMass"]), 6),
                "mass_error_ppm": c.get("mass_error_ppm"),
                "fragmenter_score": mf["fragmenter_score"],
                "explained_peaks": mf["explained_peaks"],
                "explained_peak_list": mf.get("explained_peak_list"),
                "explained_peak_formulas": mf.get("explained_peak_formulas"),
                "peaks_used": _safe_int(mf.get("peaks_used"), len(peaks)),
                "pubmed_count": _safe_int(c.get("PubMed_Count")),
                "patent_count": _safe_int(c.get("Patent_Count")),
                "anno_type_count": _safe_int(c.get("AnnoTypeCount")),
                "norman_sle": _safe_int(c.get("NORMANSLE")),
                "agrochem_info": _safe_int(c.get("AgroChemInfo")),
                "drug_medic_info": _safe_int(c.get("DrugMedicInfo")),
                "pharmaco_info": _safe_int(c.get("PharmacoInfo")),
                "toxicity_info": _safe_int(c.get("ToxicityInfo")),
                "is_pfas": bool(c["IsPFAS"]) if c.get("IsPFAS") is not None else None,
            }
        )

    _compute_normalized_scores(merged)
    merged.sort(key=lambda c: _rank_key(c, "fragmenter_score"))

    result = {
        "tool": "run_metfrag_scoring",
        "status": "ok",
        "precursor_mz": round(float(precursor_mz), 5),
        "adduct": norm_adduct,
        "neutral_mass": round(neutral_mass, 5),
        "ppm": ppm,
        "formula_filter": formula,
        "total_candidates": len(candidates),
        # A query that hits LIMIT may omit additional CIDs. Keep the baseline query unchanged.
        "candidate_pool_truncated": len(candidates) >= max_candidates,
        "input_peaks": peaks,
        "frag_abs_da": frag_abs_da,
        "frag_rel_ppm": frag_rel_ppm,
        "prefiltered_identifiers": prefiltered,
        "scored_candidates": merged,
    }
    if use_cache:
        write_json(cache_file, result)
    return result


def _rank_key(row: dict, sort_key: str) -> tuple:
    # Never break fragmentation ties with literature counts or input order.
    return (-row[sort_key], -row["explained_peaks"], row["inchikey14"], row["identifier"])


def dedup_by_inchikey14(scored_candidates: List[Dict[str, Any]], sort_key: str) -> List[Dict[str, Any]]:
    """Rank candidates by sort_key and deduplicate by InChIKey-14 (keeping best-scoring stereoisomer/CID)."""
    ranked = sorted(scored_candidates, key=lambda row: _rank_key(row, sort_key))
    seen = set()
    out: List[Dict[str, Any]] = []
    for item in ranked:
        ik14 = item.get("inchikey14", "")
        if ik14 and ik14 in seen:
            continue
        if ik14:
            seen.add(ik14)
        out.append(item)
    return out


def _match_observations(row: dict, observed: dict[float, list[int]]) -> tuple[str, set[int]]:
    """ExplPeaks contains observed m/z and rescaled intensity, never theoretical fragment masses."""
    raw, count = row.get("explained_peak_list"), row.get("explained_peaks")
    if raw == "NA" and count == 0:
        return "ok", set()
    if not isinstance(raw, str) or raw in ("NA", ""):
        return "unavailable", set()
    matches = set()
    for token in raw.split(";"):
        try:
            mz, intensity = map(float, token.split("_"))
        except ValueError:
            return "malformed", set()
        if not (math.isfinite(mz) and math.isfinite(intensity) and mz > 0 and intensity >= 0):
            return "malformed", set()
        # Compare against the exact .6f written to Java, not a theoretical matching window.
        ids = observed.get(mz, [])
        if not ids:
            return "unmapped", set()
        if len(ids) != 1 or ids[0] in matches:
            return "ambiguous", set()
        matches.add(ids[0])
    if len(matches) != count:
        return "count_mismatch", set()
    return "ok", matches


def compare_fragment_evidence(raw_result: dict, candidates: list[dict], *, compact: bool = False) -> dict:
    """Compare a chosen subset of raw rows without changing their scores or order.

    p1 denotes the first input peak, even when excluded peaks make the numbering sparse.
    Intensity fractions always use all positive input peaks below the precursor exclusion
    window, including peaks for which Java made no assignment. Only the display is capped.
    """
    precursor = raw_result.get("precursor_mz") or 0.0
    margin = (raw_result.get("frag_abs_da", DEFAULT_FRAG_ABS_DA)
              + precursor * raw_result.get("frag_rel_ppm", DEFAULT_FRAG_REL_PPM) * 1e-6)
    observed = defaultdict(list)
    fragments = {}
    for i, (mz, intensity) in enumerate(raw_result.get("input_peaks", []), 1):
        if intensity > 0 and mz > 0:
            observed[float(f"{mz:.6f}")].append(i)
            if mz < precursor - margin:
                fragments[i] = [mz, intensity]
    total = math.fsum(pair[1] for pair in fragments.values())
    assignments = {}
    counts = Counter()
    for row in candidates:
        status, hits = _match_observations(row, observed) if total else ("unavailable", set())
        hits.intersection_update(fragments)
        assignments[row["identifier"]] = (status, hits)
        counts.update(hits)

    complete = bool(candidates) and all(status == "ok" for status, _ in assignments.values())
    comparable = complete and len(assignments) > 1
    display = sorted(fragments, key=lambda i: (-fragments[i][1], i))
    if compact and len(display) > 24:
        # Preserve strong signals and make room for weaker differences between assignments.
        differences = [i for i in display if 0 < counts[i] < len(assignments)] if comparable else []
        display = list(dict.fromkeys(display[:12] + differences + display))[:24]

    by_cid = {}
    for cid, (status, hits) in assignments.items():
        ok = status == "ok"
        by_cid[cid] = {
            "peak_evidence_status": status,
            "matched_peak_count": len(hits) if ok else None,
            "matched_peak_ids": [f"p{i}" for i in display if i in hits] if ok else None,
            "explained_intensity_fraction": round(math.fsum(fragments[i][1] for i in hits) / total, 6) if ok else None,
            "exclusive_peak_count": sum(counts[i] == 1 for i in hits) if comparable else None,
            "exclusive_peak_ids": [f"p{i}" for i in display if i in hits and counts[i] == 1] if comparable else None,
        }
    comparison = {
        "candidate_count": len(candidates),
        "complete": complete,
        "input_fragment_count": len(fragments),
        "precursor_exclusion_da": margin,
        "peaks": {f"p{i}": fragments[i] for i in display},
        "peaks_truncated": len(display) < len(fragments),
        "shared_peak_ids": [f"p{i}" for i in display if counts[i] > 1] if comparable else None,
        "unexplained_peak_ids": [f"p{i}" for i in display if not counts[i]] if complete else None,
        "scope": ("pN = input peak N [m/z, intensity]. IDs show selected peaks only. Counts and fractions "
                  "use all input peaks below precursor minus exclusion. Exclusive is relative to returned "
                  "candidates only. Predicted assignments are not proof of identity."),
    }
    return {"fragment_comparison": comparison, "by_cid": by_cid}


def format_metfrag_for_agent(
    raw_result: Dict[str, Any],
    top_k: int = METFRAG_TOP_K_FOR_AGENT,
    include_exposure_summary: bool = False,
) -> Dict[str, Any]:
    """
    Truncate MetFrag output to Top-K unique InChIKey-14 candidates so the LLM context stays clean.
    By default returns purely fragmentation evidence (knowledge comes from Tool 5 so ablation A2 is clean!).
    """
    scored = raw_result.get("scored_candidates", [])
    deduped = dedup_by_inchikey14(scored, sort_key="fragmenter_score")
    selected = deduped[:top_k]
    evidence = compare_fragment_evidence(raw_result, selected, compact=True)

    # Use the same metadata-independent order across agent modes.
    compact: List[Dict[str, Any]] = []
    for rank, item in enumerate(selected, start=1):
        entry: Dict[str, Any] = {
            "frag_rank": rank,
            "identifier": item["identifier"],
            "inchikey14": item["inchikey14"],
            "inchikey": item.get("inchikey", ""),
            "name": item["name"],
            "formula": item["formula"],
            "smiles": item["smiles"],
            "mass_error_ppm": item["mass_error_ppm"],
            "fragmenter_score": item["fragmenter_score"],
            "fragmenter_score_norm": item["c2_score"],
            "explained_peaks": item["explained_peaks"],
            "peaks_used": item["peaks_used"],
            **evidence["by_cid"][item["identifier"]],
        }
        if include_exposure_summary:
            entry["pubmed_count"] = item["pubmed_count"]
            entry["patent_count"] = item["patent_count"]
            entry["is_pfas"] = item["is_pfas"]
        compact.append(entry)

    return {
        "tool": "run_metfrag_scoring",
        "status": raw_result.get("status"),
        "precursor_mz": raw_result.get("precursor_mz"),
        "adduct": raw_result.get("adduct"),
        "ppm": raw_result.get("ppm"),
        "formula_filter": raw_result.get("formula_filter"),
        "total_candidates_scored": len(scored),
        "prefiltered_identifiers": raw_result.get("prefiltered_identifiers", []),
        "error": raw_result.get("error"),
        "unique_connectivity_candidates": len(deduped),
        "candidate_pool_truncated": raw_result.get("candidate_pool_truncated", False),
        "top_candidates_truncated": len(deduped) > len(selected),
        "fragment_comparison": evidence["fragment_comparison"],
        "top_candidates": compact,
    }
