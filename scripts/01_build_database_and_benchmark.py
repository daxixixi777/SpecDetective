"""
Step 1: Index PubChemLite CSV -> SQLite, build zero-leakage MassBank blind benchmark
(100 in-DB + 20 out-of-DB), and build purged MassBank reference cache for ModifiedCosine.

Usage:
    E:\MSagent\.conda\python.exe scripts/01_build_database_and_benchmark.py
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.artifacts import atomic_write, write_json, file_hash
from src.config import (
    BENCHMARK_DIR,
    BENCHMARK_IN_DB_JSONL,
    BENCHMARK_OUT_DB_JSONL,
    BENCHMARK_SUMMARY_JSON,
    MASSBANK_NIST_MSP,
    MASSBANK_REF_PKL,
    PUBCHEMLITE_CSV,
    PUBCHEMLITE_SQLITE,
    RANDOM_SEED,
)
from src.tools.pubchemlite_db import PubChemLiteDB, build_pubchemlite_sqlite
from src.utils.chemistry import ppm_error, precursor_to_neutral_mass
from src.utils.msp_parser import (
    ENVIRONMENTAL_CONTRIBUTORS,
    clean_peaks,
    is_hrms_record,
    iter_massbank_nist_msp,
)


def _quality_score(rec: Dict[str, Any], cleaned_peaks: List[List[float]]) -> Tuple[int, int, int, float]:
    """Rank multiple spectra of the same compound to select the highest-quality representative."""
    is_env = 1 if rec["contributor"] in ENVIRONMENTAL_CONTRIBUTORS else 0
    is_orbitrap = 1 if ("ITFT" in str(rec["instrument_type"]).upper() or "ORBITRAP" in str(rec["instrument"]).upper()) else 0
    n_peaks = len(cleaned_peaks)
    # Prefer rich, informative fragmentation spectra (8 to 60 peaks)
    peak_sweet_spot = 1 if 8 <= n_peaks <= 60 else 0
    # Slight preference for moderate collision energies (20-45 eV / ramp)
    ce_str = str(rec.get("collision_energy", "")).lower()
    ce_bonus = 1.0 if any(k in ce_str for k in ("ramp", "20", "30", "35", "40", "45")) else 0.0
    return (is_env, is_orbitrap, peak_sweet_spot, ce_bonus + min(n_peaks, 40) * 0.01)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build PubChemLite SQLite index & zero-leakage MassBank benchmark.")
    parser.add_argument("--rebuild-sqlite", action="store_true", help="Force rebuild of PubChemLite SQLite index.")
    parser.add_argument("--n-in-db", type=int, default=100, help="Number of in-DB benchmark compounds (default 100).")
    parser.add_argument("--n-out-db", type=int, default=20, help="Number of out-of-DB unknown compounds (default 20).")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random seed for reproducible sampling.")
    args = parser.parse_args()
    if args.n_in_db <= 0 or args.n_out_db < 0:
        parser.error("In-DB count must be positive and out-of-DB count non-negative")

    rng = random.Random(args.seed)
    t0 = time.perf_counter()

    print(f"[1/4] Indexing PubChemLite CSV -> SQLite ({PUBCHEMLITE_CSV.name})...")
    idx_info = build_pubchemlite_sqlite(
        csv_path=PUBCHEMLITE_CSV,
        sqlite_path=PUBCHEMLITE_SQLITE,
        overwrite=args.rebuild_sqlite,
    )
    print(f"      Done: {idx_info['total_rows']:,} rows ({idx_info['pfas_rows']:,} OECD PFAS), rebuilt={idx_info['rebuilt']}")

    db = PubChemLiteDB(PUBCHEMLITE_SQLITE)
    existing = [BENCHMARK_IN_DB_JSONL, BENCHMARK_OUT_DB_JSONL, MASSBANK_REF_PKL, BENCHMARK_SUMMARY_JSON]
    if any(p.exists() for p in existing):
        if not all(p.exists() for p in existing):
            raise SystemExit("Incomplete existing benchmark. Select a new MSAGENT_BENCHMARK name.")
        summary = json.loads(BENCHMARK_SUMMARY_JSON.read_text(encoding="utf-8"))
        if (args.seed, args.n_in_db, args.n_out_db) != (
            summary["seed"], summary["benchmark_in_db_count"], summary["benchmark_out_db_count"]
        ):
            raise SystemExit("Preserving existing sample set. Select a new MSAGENT_BENCHMARK name.")
        test_keys = set()
        for p, inside in [(BENCHMARK_IN_DB_JSONL, True), (BENCHMARK_OUT_DB_JSONL, False)]:
            for line in p.read_text(encoding="utf-8").splitlines():
                key = json.loads(line)["inchikey14"]
                if key in test_keys or bool(db.get_by_first_block(key)) != inside:
                    raise ValueError(f"Invalid benchmark membership for {key}")
                test_keys.add(key)
        with MASSBANK_REF_PKL.open("rb") as fh:
            ref_keys = {r["inchikey14"] for r in pickle.load(fh)}
        if test_keys & ref_keys or len(test_keys) != args.n_in_db + args.n_out_db:
            raise ValueError("Reference overlap or incomplete benchmark")
        print(f"Validated existing {len(test_keys)} peaks, no reference overlap. Preserved {BENCHMARK_DIR}")
        return
    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    pcl_first_blocks = db.get_all_first_blocks()
    print(f"      Unique InChIKey-14 blocks in PubChemLite: {len(pcl_first_blocks):,}")

    print(f"[2/4] Streaming and quality-filtering MassBank ({MASSBANK_NIST_MSP.name})...")
    total_raw = 0
    valid_hrms_records: List[Dict[str, Any]] = []
    # Map (inchikey14, ion_mode) -> list of (quality_tuple, record)
    by_compound_pol: Dict[Tuple[str, str], List[Tuple[Tuple[int, int, int, float], Dict[str, Any]]]] = defaultdict(list)

    for rec in iter_massbank_nist_msp(MASSBANK_NIST_MSP):
        total_raw += 1
        if rec["spectrum_type"] not in ("MS2", "MS/MS"):
            continue
        if rec["ion_mode"] not in ("POSITIVE", "NEGATIVE"):
            continue
        if rec["adduct"] != ("[M+H]+" if rec["ion_mode"] == "POSITIVE" else "[M-H]-"):
            continue
        if not rec["inchikey14"] or not rec["smiles"] or not rec["formula"]:
            continue
        if not is_hrms_record(rec):
            continue

        pmz = float(rec["precursor_mz"])
        if not (100.0 <= pmz <= 900.0):
            continue

        # Verify precursor m/z matches reported ExactMass within 15 ppm if ExactMass is provided
        exact_mass = float(rec["exact_mass"])
        try:
            calc_neutral = precursor_to_neutral_mass(pmz, str(rec["adduct"]))
        except ValueError:
            continue
        if exact_mass > 50.0 and abs(ppm_error(calc_neutral, exact_mass)) > 15.0:
            continue

        c_peaks = clean_peaks(rec["peaks"], precursor_mz=pmz, min_rel_intensity=0.005, max_peaks=120)
        if len(c_peaks) < 5:
            continue

        clean_rec = {
            "db_id": rec["db_id"],
            "contributor": rec["contributor"],
            "name": rec["name"],
            "inchikey": rec["inchikey"],
            "inchikey14": rec["inchikey14"],
            "smiles": rec["smiles"],
            "formula": rec["formula"],
            "ion_mode": rec["ion_mode"],
            "adduct": rec["adduct"],
            "precursor_mz": round(pmz, 5),
            "neutral_mass": round(calc_neutral, 5),
            "instrument_type": rec["instrument_type"],
            "instrument": rec["instrument"],
            "collision_energy": rec["collision_energy"],
            "peaks": c_peaks,
        }
        valid_hrms_records.append(clean_rec)
        q = _quality_score(clean_rec, c_peaks)
        by_compound_pol[(clean_rec["inchikey14"], clean_rec["ion_mode"])].append((q, clean_rec))

    print(f"      Scanned {total_raw:,} raw MSP spectra -> {len(valid_hrms_records):,} valid HRMS MS2 spectra "
          f"({len(by_compound_pol):,} unique compound-polarity pairs).")

    print(f"[3/4] Stratified sampling: {args.n_in_db} in-DB + {args.n_out_db} out-of-DB...")
    # Pick best 1 spectrum per unique InChIKey-14 (ensuring a compound never appears in both Pos and Neg test sets)
    best_per_ik14: Dict[str, List[Tuple[Tuple[int, int, int, float], Dict[str, Any]]]] = defaultdict(list)
    for (ik14, _pol), items in by_compound_pol.items():
        items.sort(key=lambda x: x[0], reverse=True)
        best_per_ik14[ik14].append(items[0])

    in_db_pools: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    out_db_pools: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for ik14, pol_choices in best_per_ik14.items():
        # Check if present in PubChemLite
        pcl_row = db.get_by_first_block(ik14) if ik14 in pcl_first_blocks else None

        if pcl_row is not None:
            # Prefer environmental contributors & verify ±5 ppm mass consistency with PubChemLite
            chosen_candidates = []
            for q, rec in pol_choices:
                err_ppm = abs(ppm_error(rec["neutral_mass"], float(pcl_row["MonoisotopicMass"])))
                if err_ppm <= 5.0:
                    chosen_candidates.append((q, rec))
            if not chosen_candidates:
                continue
            # Prefer NEGATIVE for PFAS so negative mode & PFAS are richly represented; otherwise best quality
            cat = PubChemLiteDB.classify_contaminant_category(pcl_row)
            if cat == "PFAS":
                neg = [x for x in chosen_candidates if x[1]["ion_mode"] == "NEGATIVE"]
                best_rec = neg[0][1] if neg else chosen_candidates[0][1]
            else:
                chosen_candidates.sort(key=lambda x: x[0], reverse=True)
                best_rec = chosen_candidates[0][1]

            best_rec = dict(best_rec)
            best_rec["category"] = cat
            best_rec["pubchemlite_cid"] = pcl_row["Identifier"]
            best_rec["is_pfas"] = bool(pcl_row.get("IsPFAS", 0))
            best_rec["norman_sle"] = int(pcl_row.get("NORMANSLE") or 0)
            best_rec["is_env_contributor"] = best_rec["contributor"] in ENVIRONMENTAL_CONTRIBUTORS
            in_db_pools[(cat, best_rec["ion_mode"])].append(best_rec)
        else:
            # Out-of-DB unknown candidate (not in PubChemLite!)
            pol_choices.sort(key=lambda x: x[0], reverse=True)
            best_rec = dict(pol_choices[0][1])
            # Prefer environmental contributors and require ≥ 6 peaks so it's a fair, informative unknown
            if len(best_rec["peaks"]) >= 6:
                best_rec["category"] = "OutOfDB_Unknown"
                best_rec["is_env_contributor"] = best_rec["contributor"] in ENVIRONMENTAL_CONTRIBUTORS
                out_db_pools[best_rec["ion_mode"]].append(best_rec)

    # Sort pools so environmental contributors come first, with deterministic random tie-breaking
    for key, pool in in_db_pools.items():
        rng.shuffle(pool)
        pool.sort(key=lambda r: r["is_env_contributor"], reverse=True)

    for key, pool in out_db_pools.items():
        rng.shuffle(pool)
        pool.sort(key=lambda r: 1 if r["is_env_contributor"] else 0, reverse=True)

    # Target stratified quotas for 100 in-DB compounds (balanced categories & ion modes)
    target_in_quotas = [
        (("PFAS", "NEGATIVE"), 15),
        (("PFAS", "POSITIVE"), 5),
        (("Pesticide", "POSITIVE"), 20),
        (("Pesticide", "NEGATIVE"), 10),
        (("Pharmaceutical", "POSITIVE"), 20),
        (("Pharmaceutical", "NEGATIVE"), 10),
        (("Industrial_Environmental", "POSITIVE"), 12),
        (("Industrial_Environmental", "NEGATIVE"), 8),
    ]
    # Scale proportionally if user passes a custom --n-in-db
    scale = args.n_in_db / 100.0
    selected_in: List[Dict[str, Any]] = []
    selected_ik14: Set[str] = set()

    for pool_key, base_quota in target_in_quotas:
        quota = max(1, round(base_quota * scale)) if args.n_in_db >= 10 else max(0, round(base_quota * scale))
        pool = in_db_pools.get(pool_key, [])
        taken = 0
        for rec in pool:
            if len(selected_in) >= args.n_in_db or taken >= quota:
                break
            if rec["inchikey14"] in selected_ik14:
                continue
            selected_ik14.add(rec["inchikey14"])
            selected_in.append(rec)
            taken += 1

    # Top up any remaining slots from priority environmental categories if a specific bucket had fewer items
    if len(selected_in) < args.n_in_db:
        fallback_order = [
            ("Pesticide", "POSITIVE"),
            ("Pharmaceutical", "POSITIVE"),
            ("Industrial_Environmental", "POSITIVE"),
            ("Pesticide", "NEGATIVE"),
            ("Pharmaceutical", "NEGATIVE"),
            ("Industrial_Environmental", "NEGATIVE"),
            ("PFAS", "NEGATIVE"),
            ("Other_Exposome", "POSITIVE"),
            ("Other_Exposome", "NEGATIVE"),
        ]
        for pool_key in fallback_order:
            for rec in in_db_pools.get(pool_key, []):
                if len(selected_in) >= args.n_in_db:
                    break
                if rec["inchikey14"] in selected_ik14:
                    continue
                selected_ik14.add(rec["inchikey14"])
                selected_in.append(rec)

    # Sample out-of-DB negative samples (balanced Pos/Neg)
    selected_out: List[Dict[str, Any]] = []
    half_out = args.n_out_db // 2
    for pol, quota in (("POSITIVE", half_out), ("NEGATIVE", args.n_out_db - half_out)):
        taken = 0
        for rec in out_db_pools.get(pol, []):
            if taken >= quota:
                break
            if rec["inchikey14"] in selected_ik14:
                continue
            selected_ik14.add(rec["inchikey14"])
            selected_out.append(rec)
            taken += 1
    # Top up out-of-DB if one polarity was short
    if len(selected_out) < args.n_out_db:
        for pol in ("POSITIVE", "NEGATIVE"):
            for rec in out_db_pools.get(pol, []):
                if len(selected_out) >= args.n_out_db:
                    break
                if rec["inchikey14"] in selected_ik14:
                    continue
                selected_ik14.add(rec["inchikey14"])
                selected_out.append(rec)

    if len(selected_in) != args.n_in_db or len(selected_out) != args.n_out_db:
        raise ValueError("Insufficient distinct compounds to meet the requested sample quotas")
    # Stable local accession for traceability. Opaque IDs are never passed to the LLM.
    for rec in selected_in + selected_out:
        rec["peak_id"] = f"Q_{rng.getrandbits(96):024x}"
    for split, records in (("in_db", selected_in), ("out_db", selected_out)):
        for rec in records:
            rec["split"] = split

    print("[4/4] Building ZERO-LEAKAGE MassBank reference library cache (purging all benchmark InChIKey-14)...")
    # Keep up to 2 diverse high-quality spectra per (inchikey14, ion_mode) for fast, comprehensive ModifiedCosine
    ref_records: List[Dict[str, Any]] = []
    purged_spectra_count = 0
    for (ik14, _pol), items in by_compound_pol.items():
        if ik14 in selected_ik14:
            purged_spectra_count += len(items)
            continue
        items.sort(key=lambda x: x[0], reverse=True)
        # Keep top 2 spectra with distinct collision energies if available
        kept = [items[0][1]]
        first_ce = items[0][1].get("collision_energy", "")
        for _q, cand_rec in items[1:]:
            if cand_rec.get("collision_energy", "") != first_ce:
                kept.append(cand_rec)
                break
        ref_records.extend(kept)

    # Strict zero-leakage assertion
    ref_ik14s = {r["inchikey14"] for r in ref_records}
    overlap = ref_ik14s & selected_ik14
    if overlap:
        raise ValueError(f"Reference leakage detected for {len(overlap)} compounds")
    atomic_write(MASSBANK_REF_PKL, pickle.dumps(ref_records, protocol=pickle.HIGHEST_PROTOCOL))
    for path, records in [(BENCHMARK_IN_DB_JSONL, selected_in), (BENCHMARK_OUT_DB_JSONL, selected_out)]:
        atomic_write(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))

    # Summarize benchmark distribution
    cat_dist: Dict[str, int] = defaultdict(int)
    pol_in_dist: Dict[str, int] = defaultdict(int)
    contrib_in_dist: Dict[str, int] = defaultdict(int)
    for r in selected_in:
        cat_dist[r["category"]] += 1
        pol_in_dist[r["ion_mode"]] += 1
        contrib_in_dist[r["contributor"]] += 1

    pol_out_dist: Dict[str, int] = defaultdict(int)
    for r in selected_out:
        pol_out_dist[r["ion_mode"]] += 1

    summary = {
        "seed": args.seed,
        "sampling": "stratified without NORMAN priority",
        "index_sha256": file_hash(PUBCHEMLITE_SQLITE),
        "reference_sha256": file_hash(MASSBANK_REF_PKL),
        "pubchemlite_file": PUBCHEMLITE_CSV.name,
        "pubchemlite_total_rows": idx_info["total_rows"],
        "pubchemlite_pfas_rows": idx_info["pfas_rows"],
        "massbank_file": MASSBANK_NIST_MSP.name,
        "massbank_raw_spectra": total_raw,
        "massbank_valid_hrms_ms2": len(valid_hrms_records),
        "benchmark_in_db_count": len(selected_in),
        "benchmark_out_db_count": len(selected_out),
        "in_db_by_category": dict(sorted(cat_dist.items())),
        "in_db_by_polarity": dict(sorted(pol_in_dist.items())),
        "in_db_top_contributors": dict(sorted(contrib_in_dist.items(), key=lambda x: x[1], reverse=True)[:10]),
        "out_db_by_polarity": dict(sorted(pol_out_dist.items())),
        "purged_benchmark_spectra_from_reference": purged_spectra_count,
        "reference_library_spectra_kept": len(ref_records),
        "reference_library_unique_compounds": len(ref_ik14s),
        "reference_overlap_count": len(overlap),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    write_json(BENCHMARK_SUMMARY_JSON, summary)

    print("\n=== BENCHMARK BUILD COMPLETE ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
