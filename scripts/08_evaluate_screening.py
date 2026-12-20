"""Offline paired audit of HRMS/MS screening against the matching step 04 C3 run."""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from filelock import FileLock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DEFAULT_MASS_TOL_PPM
from src.experiments import FILES, benchmark, format_rate, read_records, run_folder
from src.records import error_label, is_success
from src.tools.offline_screen import screen_hrms
from src.tools.pubchemlite_db import PubChemLiteDB
from src.utils.artifacts import digest, file_hash, write_json


def compare_peak(peak: dict, baseline: dict, db: PubChemLiteDB) -> dict:
    """Reconstruct the C3 order from the new output before allowing a paired evaluation."""
    if any(baseline[k] != peak[k] for k in ("precursor_mz", "adduct", "ion_mode")):
        raise ValueError("C3 input mismatch")
    truth = peak["inchikey14"]
    full = peak.get("inchikey")
    if baseline["ground_truth"].get("inchikey") != full or (full and full[:14] != truth):
        raise ValueError("C3 truth mismatch")
    if (peak["split"] == "in_db") != bool(db.get_by_first_block(truth)):
        raise ValueError("Benchmark membership does not match the current candidate database")

    # Do not pass benchmark identifiers, truth, category or split to the screening code.
    query = {k: peak[k] for k in ("precursor_mz", "adduct", "peaks", "ion_mode", "instrument_type",
                                    "instrument", "collision_energy", "route", "ms_level", "charge") if k in peak}
    result = screen_hrms(query, db)
    if result.get("error") or result["ppm"] != DEFAULT_MASS_TOL_PPM:
        raise ValueError("Screening failed or used another mass window")
    old = baseline["prediction"]["top5_candidates"]
    new = result["candidates"]
    original_order = sorted(new, key=lambda c: c["c3_rank"])
    if len(old) > 5 or len(old) != len(new) or len({c["inchikey14"] for c in old}) != len(old):
        raise ValueError("Missing, extra or duplicate C3 candidates")
    if [c["rank"] for c in new] != list(range(1, len(new) + 1)):
        raise ValueError("Invalid screening ranks")
    if baseline["telemetry"]["status"] != ("ok" if old else "no_candidates"):
        raise ValueError("C3 status inconsistent with its shortlist")
    # Verify cached CIDs and even empty queries independently against the local mass window.
    db_rows = db.search_by_precursor(peak["precursor_mz"], peak["adduct"], ppm=DEFAULT_MASS_TOL_PPM,
                                      max_candidates=300)
    identities = {r["Identifier"]: r["InChIKey"] for r in db_rows}
    if bool(old) != bool(db_rows):
        raise ValueError("Cached candidate presence disagrees with the mass query")
    for rank, (a, b) in enumerate(zip(old, original_order), 1):
        ik = identities.get(a["identifier"])
        if (a["rank"] != rank or b["c3_rank"] != rank or not ik or ik[:14] != a["inchikey14"]
                or ik != a["inchikey"] or a.get("grounded_in_tools") is not True
                or any(a[k] != b[k] for k in ("identifier", "inchikey", "inchikey14", "explained_peaks"))
                or a["explained_peaks"] < 0 or round(a["score"], 6) != b["c3_score"]):
            raise ValueError(f"Unpaired C3 candidate at rank {rank}")
    expected = ("no_candidates" if not new else
                "tentative_candidates" if any(r["explained_peaks"] for r in new) else "no_fragment_support")
    if result["status"] != expected:
        raise ValueError("Inconsistent screening status")

    def rank_of(rows, field, target):
        return next((r["rank"] for r in rows if target and r[field] == target), None)

    paired = {"screen_status": expected, "pool_at_limit": result["candidate_pool_truncated"],
              "full_key_available": bool(full and len(full) == 27)}
    for mode, rows in (("c3", old), ("screen", new)):
        paired[mode] = {"ids": [c["identifier"] for c in rows],
                        "rank14": rank_of(rows, "inchikey14", truth),
                        "rank_full": rank_of(rows, "inchikey", full)}
    return paired


def _metrics(rows: list[dict], mode: str, field: str) -> dict:
    ranks = [r[mode][field] for r in rows]
    return {"n": len(ranks), **{f"top{k}": round(sum(v is not None and v <= k for v in ranks) / len(ranks), 6)
                                if ranks else None for k in (1, 5)}}


def evaluate(peaks: list[dict], baseline: list[dict], db: PubChemLiteDB) -> dict:
    """Report failures separately. A valid empty shortlist is a retrieval miss in the in-DB split."""
    c3 = {r["peak_id"]: r for r in baseline}
    rows = []
    for p in peaks:
        row = {k: p[k] for k in ("peak_id", "split", "name")}
        rows.append(row)
        previous = c3.get(p["peak_id"])
        if previous is None:
            row["status"] = "missing_c3"
        elif previous.get("status") != "completed" or not is_success(previous):
            row["status"] = "failed_c3"
        else:
            try:
                row.update(compare_peak(p, previous, db), status="paired")
            except Exception as exc:
                row.update(status="pair_failed", error=error_label(exc))

    paired = [r for r in rows if r["status"] == "paired"]
    inside = [r for r in paired if r["split"] == "in_db"]
    full = [r for r in inside if r["full_key_available"]]
    changes = [r for r in inside if r["c3"]["ids"][:1] != r["screen"]["ids"][:1]]
    return {
        "planned": len(peaks), "paired": len(paired), "complete": len(paired) == len(peaks),
        "coverage": dict(Counter(r["status"] for r in rows)),
        "screen_status": {split: dict(Counter(x["screen_status"] for x in paired if x["split"] == split))
                          for split in ("in_db", "out_db")},
        "in_db": {mode: {"connectivity": _metrics(inside, mode, "rank14"),
                         "full_key_agreement": _metrics(full, mode, "rank_full")} for mode in ("c3", "screen")},
        "changed_top1": [r["peak_id"] for r in changes],
        "corrected_top1": [r["peak_id"] for r in changes if r["screen"]["rank14"] == 1],
        "lost_top1": [r["peak_id"] for r in changes if r["c3"]["rank14"] == 1],
        "notes": [
            "Retrospective comparison of the same C3 shortlist, not an independent validation or an LLM result.",
            "Top-k compares candidate order on paired in-DB peaks, including valid empty and unsupported lists.",
            "Connectivity ignores stereochemistry. Full-key agreement is a database representation check.",
            "No candidates or no assigned fragments does not establish sample absence or correct rejection.",
            "Input and ranking can reuse the same local MetFrag cache. Pairing checks do not validate spectra.",
        ],
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--limit", type=int, default=0, help="Same subset size used in step 04 (0 = all)")
    parser.add_argument("--only-in-db", action="store_true")
    args = parser.parse_args()
    peaks = benchmark(args.limit, args.only_in_db)
    folder = run_folder(peaks, DEFAULT_MASS_TOL_PPM)
    path = folder / FILES["C3"]
    if not path.is_file():
        raise SystemExit(f"Run step 04 on the same subset at {DEFAULT_MASS_TOL_PPM:g} ppm first. Expected {path}")
    with FileLock(str(folder / "baseline.lock"), timeout=0):
        baseline = read_records(folder, "C3", peaks)
        report = evaluate(peaks, baseline, PubChemLiteDB())
        report.update(baseline_run=folder.name, ppm=DEFAULT_MASS_TOL_PPM,
                      c3_sha256=file_hash(path), manifest_sha256=file_hash(folder / "manifest.json"),
                      evaluator_sha256=file_hash(Path(__file__)))
        output = folder / f"screening_eval_{digest(report)[:16]}.json"
        write_json(output, report)
    print(f"Paired {report['paired']}/{report['planned']} | {output}")
    for mode, stats in report["in_db"].items():
        acc = stats["connectivity"]
        print(f"{mode} n={acc['n']} Top-1={format_rate(acc['top1'])} Top-5={format_rate(acc['top5'])} "
              f"full-key Top-1={format_rate(stats['full_key_agreement']['top1'])}")
    print(f"Corrected {len(report['corrected_top1'])}, lost {len(report['lost_top1'])}")
    if not report["complete"]:
        raise SystemExit("Incomplete pairing. See the report for errors and missing C3 records.")


if __name__ == "__main__":
    main()
