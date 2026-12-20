"""
Step 4: Batch run C2 (MetFrag FragmenterScore only) and C3 (MetFrag + PubChemLite equal-weight)
baselines across the entire blind benchmark (100 in-DB + 20 out-of-DB).
Also pre-populates the shared MetFrag disk cache so A1/A2/A3 reuse it instantaneously!

Usage:
    E:\MSagent\.conda\python.exe scripts/04_run_baselines_c2_c3.py
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Tuple
from filelock import FileLock

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments import Checkpoint, benchmark, run_folder
from src.records import error_label, failed_record, peak_metadata
from src.eval.metrics import evaluate_method
from src.tools.metfrag_tool import dedup_by_inchikey14, run_metfrag_scoring
from src.tools.pubchemlite_db import PubChemLiteDB
from src.utils.routing import validate_hrms_peak


def _run_one_peak(peak: Dict[str, Any], db: PubChemLiteDB, ppm: float) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    validate_hrms_peak(peak)
    t0 = time.perf_counter()
    raw = run_metfrag_scoring(
        db=db,
        precursor_mz=float(peak["precursor_mz"]),
        adduct=str(peak["adduct"]),
        peaks=peak["peaks"],
        ppm=ppm,
        formula=None,
        use_cache=True,
    )
    elapsed = round(time.perf_counter() - t0, 3)
    if raw.get("status") not in ("ok", "no_candidates") or raw.get("error"):
        raise RuntimeError(raw.get("error") or "MetFrag failed")
    scored = raw.get("scored_candidates", [])
    if raw["status"] == "ok" and not scored:
        raise RuntimeError("Empty response from MetFrag")

    def _pack(mode: str, sort_key: str) -> Dict[str, Any]:
        ranked = dedup_by_inchikey14(scored, sort_key=sort_key)
        top5 = [
            {
                "rank": i + 1,
                "identifier": c["identifier"],
                "inchikey14": c["inchikey14"],
                "inchikey": c["inchikey"],
                "name": c["name"],
                "formula": c["formula"],
                "score": c[sort_key],
                "fragmenter_score": c["fragmenter_score"],
                "explained_peaks": c["explained_peaks"],
                "pubmed_count": c["pubmed_count"],
                "grounded_in_tools": True,
            }
            for i, c in enumerate(ranked[:5])
        ]
        tie_size = sum((c[sort_key], c["explained_peaks"]) ==
                       (ranked[0][sort_key], ranked[0]["explained_peaks"]) for c in ranked)
        return {
            **peak_metadata(peak, mode), "status": "completed",
            "top_tie_size": tie_size,
            "prefiltered_identifiers": raw.get("prefiltered_identifiers", []),
            "prediction": {
                "schymanski_level": None, "structure_abstained": None,
                "predicted_formula": top5[0]["formula"] if top5 else "",
                "top5_candidates": top5,
                "reasoning": f"Ranking by {sort_key} over {len(ranked)} distinct candidates.",
            },
            "hallucination_audit": None,
            "telemetry": {
                "api_calls": 0,
                "tool_calls": 1,
                "total_tokens": 0,
                "elapsed_sec": elapsed,
                "status": raw.get("status"),
            },
        }

    return _pack("C2", "c2_score"), _pack("C3", "c3_score")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run C2 and C3 MetFrag baselines across benchmark.")
    parser.add_argument("--ppm", type=float, default=5.0, help="Precursor mass window in ppm (default 5.0).")
    parser.add_argument("--workers", type=int, default=4, help="Parallel Java MetFrag workers (default 4).")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on number of peaks (0 = all).")
    parser.add_argument("--only-in-db", action="store_true")
    parser.add_argument("--fresh", action="store_true", help="Archive previous output and rescore.")
    args = parser.parse_args()
    if not math.isfinite(args.ppm) or args.ppm <= 0 or args.workers < 1:
        parser.error("Expected positive ppm and at least one worker")
    peaks = benchmark(args.limit, args.only_in_db)
    folder = run_folder(peaks, args.ppm)
    db = PubChemLiteDB()
    print(f"Baseline output: {folder}")
    failures = 0
    with FileLock(str(folder / "baseline.lock"), timeout=0):
        checkpoints = [Checkpoint(folder, mode, peaks, args.fresh) for mode in ("C2", "C3")]
        pending = {p["peak_id"]: p for cp in checkpoints for p in cp.todo}
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(_run_one_peak, p, db, args.ppm): p for p in pending.values()}
            for future in tqdm(as_completed(futures), total=len(futures), desc="MetFrag"):
                peak = futures[future]
                try:
                    rows = future.result()
                except Exception as exc:
                    rows = [failed_record(peak, mode, error_label(exc)) for mode in ("C2", "C3")]
                for cp, row in zip(checkpoints, rows):
                    cp.add(row)
                    cp.save()
        for mode, cp in zip(("C2", "C3"), checkpoints):
            metrics = evaluate_method(list(cp.rows.values()), planned=peaks)
            failures += metrics["coverage"]["failed"]
            print(mode, metrics["coverage"], metrics["in_db_accuracy"], "Top ties:", metrics["top_score_ties"])
    if failures:
        raise SystemExit("Some MetFrag tasks failed. Inspect the saved errors and resume.")


if __name__ == "__main__":
    main()
