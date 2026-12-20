"""
Step 2: Offline verification of all 5 mass spectrometry tools (NO API key required).
Tests positive pesticide/drug, negative PFAS, and out-of-DB unknown spectra.

Usage:
    E:\MSagent\.conda\python.exe scripts/02_test_tools.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import BENCHMARK_IN_DB_JSONL, BENCHMARK_OUT_DB_JSONL
from src.eval.metrics import load_jsonl
from src.tools.metfrag_tool import dedup_by_inchikey14, run_metfrag_scoring
from src.tools.pubchemlite_db import PubChemLiteDB
from src.tools.spectral_tool import SpectralAnalogSearcher
from src.tools.toolbox import PeakToolbox


def main() -> None:
    in_peaks = load_jsonl(BENCHMARK_IN_DB_JSONL)
    out_peaks = load_jsonl(BENCHMARK_OUT_DB_JSONL)
    if not in_peaks:
        print("ERROR: Benchmark files not found. Run scripts/01_build_database_and_benchmark.py first.")
        sys.exit(1)

    # Pick 3 diverse real test peaks: 1 positive, 1 negative PFAS (or negative), 1 out-of-DB
    pos_peak = next((p for p in in_peaks if p["ion_mode"] == "POSITIVE"), in_peaks[0])
    pfas_peak = next(
        (p for p in in_peaks if p.get("category") == "PFAS" and p["ion_mode"] == "NEGATIVE"),
        next((p for p in in_peaks if p["ion_mode"] == "NEGATIVE"), in_peaks[-1]),
    )
    samples = [pos_peak, pfas_peak]
    if out_peaks:
        samples.append(out_peaks[0])

    print("Loading PubChemLite SQLite & zero-leakage MassBank reference cache...")
    t0 = time.perf_counter()
    db = PubChemLiteDB()
    analog_searcher = SpectralAnalogSearcher()
    analog_searcher._ensure_loaded()
    print(f"Loaded in {time.perf_counter() - t0:.2f}s.\n")

    failures = []
    for peak in samples:
        print("=" * 85)
        print(
            f"PEAK: {peak['peak_id']} | Split={peak['split']} | Category={peak['category']} | "
            f"True={peak['name']} ({peak['formula']}, {peak['inchikey14']})"
        )
        print(f"      m/z={peak['precursor_mz']} | Adduct={peak['adduct']} | Peaks={len(peak['peaks'])}")
        tb = PeakToolbox(peak_record=peak, db=db, analog_searcher=analog_searcher)

        # Tool 1: msbuddy
        t1 = time.perf_counter()
        r1 = tb.execute("infer_molecular_formulas", {"ppm": 10.0, "top_k": 5})
        print(f"\n[Tool 1 - msbuddy] ({time.perf_counter()-t1:.2f}s) status={r1['engine_status']}")
        print("  msbuddy Top formulas:", [f"{x['formula']} (p={x['probability']})" for x in r1["msbuddy_top_formulas"]])
        print("  PCL mass formulas:   ", [f"{x['formula']} (n={x['candidate_count']})" for x in r1["pubchemlite_mass_matched_formulas"]])

        # Tool 2: PubChemLite candidate search
        t2 = time.perf_counter()
        r2 = tb.execute("search_pubchemlite_candidates", {"ppm": 5.0, "limit": 10})
        print(f"\n[Tool 2 - PubChemLite] ({time.perf_counter()-t2:.3f}s) matching_rows={r2['total_matching_rows']}")

        # Tool 3: MetFrag micro-CSV scoring + check C2 & C3 rank
        t3 = time.perf_counter()
        raw_mf = run_metfrag_scoring(
            db=db,
            precursor_mz=float(peak["precursor_mz"]),
            adduct=str(peak["adduct"]),
            peaks=peak["peaks"],
            ppm=5.0,
        )
        r3 = tb.execute("run_metfrag_scoring", {"ppm": 5.0, "top_k": 15})
        c2_ranked = dedup_by_inchikey14(raw_mf["scored_candidates"], "c2_score")
        c3_ranked = dedup_by_inchikey14(raw_mf["scored_candidates"], "c3_score")
        true_ik14 = peak["inchikey14"]
        c2_rk = next((i + 1 for i, c in enumerate(c2_ranked) if c["inchikey14"] == true_ik14), None)
        c3_rk = next((i + 1 for i, c in enumerate(c3_ranked) if c["inchikey14"] == true_ik14), None)
        print(f"\n[Tool 3 - MetFrag] ({time.perf_counter()-t3:.2f}s) status={r3['status']} scored={r3['total_candidates_scored']}")
        print(f"  True compound rank -> C2(frag): {c2_rk} | C3(MetFrag+PCL): {c3_rk}")
        for c in r3["top_candidates"][:3]:
            mark = " <-- TRUE" if c["inchikey14"] == true_ik14 else ""
            print(f"    #{c['frag_rank']} CID={c['identifier']} {c['name']} ({c['formula']}) frag={c['fragmenter_score']} expl={c['explained_peaks']}{mark}")

        # Tool 4: matchms ModifiedCosine analog search
        t4 = time.perf_counter()
        r4 = tb.execute("search_spectral_analogs", {"top_k": 3})
        print(f"\n[Tool 4 - matchms ModifiedCosine] ({time.perf_counter()-t4:.2f}s) scanned={r4['scanned_reference_spectra']}")
        for a in r4["analogs"]:
            print(
                f"    ModCos={a['modified_cosine']} (matches={a['modified_matched_peaks']}) "
                f"Δm/z={a['delta_mz_da']:+.4f} [{a['delta_mz_interpretation']}] | {a['ref_name']} ({a['ref_formula']})"
            )

        # Tool 5: Environmental knowledge
        top_ids = [c["identifier"] for c in r3["top_candidates"][:5]]
        t5 = time.perf_counter()
        r5 = tb.execute("get_exposure_knowledge", {"identifiers": top_ids}) if top_ids else {"found": 0, "records": []}
        print(f"\n[Tool 5 - Exposure Knowledge] ({time.perf_counter()-t5:.3f}s) found={r5['found']}")
        for rec in r5["records"][:3]:
            print(f"    CID={rec['identifier']} {rec['name']}: tags={rec['environmental_tags']} PubMed={rec['pubmed_count']} Patent={rec['patent_count']}")
        if r1["engine_status"] != "ok" or not r1["msbuddy_top_formulas"]:
            failures.append(f"{peak['peak_id']}: {r1['engine_status']}")
        if r3["status"] not in ("ok", "no_candidates") or r3.get("error"):
            failures.append(f"{peak['peak_id']}: {r3.get('error')}")
        if peak["split"] == "in_db" and (not r2["candidates"] or not c2_rk or not c3_rk):
            failures.append(f"{peak['peak_id']}: missing known candidate")
        if not r4["scanned_reference_spectra"] or any(a["ref_inchikey14"] == true_ik14 for a in r4["analogs"]):
            failures.append(f"{peak['peak_id']}: missing or leaking reference library")
        if r5["found"] != len(top_ids):
            failures.append(f"{peak['peak_id']}: missing exposure record")
        print()

    if failures:
        raise SystemExit("\n".join(failures))
    print("ALL 5 OFFLINE TOOLS VERIFIED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
