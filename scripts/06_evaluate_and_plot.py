"""Report completion for each method and compare only matched, valid observations."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_api_config
from src.eval.metrics import evaluate_method, extract_poster_cases
from src.eval.plotting import generate_all_figures
from src.experiments import FILES, benchmark, format_rate, read_records, run_folder
from src.records import is_success
from src.utils.artifacts import digest, file_hash, write_json


def matched_records(loaded):
    successful = [{r["peak_id"] for r in records if is_success(r)} for records in loaded.values()]
    common = set.intersection(*successful) if successful else set()
    return {mode: [r for r in records if r["peak_id"] in common] for mode, records in loaded.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=["tongji", "deepseek"])
    parser.add_argument("--ppm", type=float, default=5.0, help="Select the baseline window.")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--only-in-db", action="store_true")
    args = parser.parse_args()
    peaks = benchmark(args.limit, args.only_in_db)
    baseline = run_folder(peaks, args.ppm)
    agent = run_folder(peaks, cfg=load_api_config(args.provider))
    loaded, summary = {}, {}
    for mode in FILES:
        folder = baseline if mode in ("C2", "C3") else agent
        rows = read_records(folder, mode, peaks)
        if rows:
            loaded[mode] = rows
            summary[mode] = evaluate_method(rows, planned=peaks)
    if not loaded:
        raise SystemExit(f"No compatible runs. Check selection and provider. Expected {baseline} or {agent}.")
    report_id = digest([loaded, file_hash(Path(__file__)),
                        file_hash(Path(__file__).parents[1] / "src/eval/metrics.py"),
                        file_hash(Path(__file__).parents[1] / "src/eval/plotting.py")])[:16]
    report = baseline.parent / "reports" / report_id
    write_json(report / "evaluation_summary.json", summary)
    print("Per-method completion and valid-sample metrics")
    for mode, metrics in summary.items():
        cov = metrics["coverage"]
        acc = metrics["in_db_accuracy"]
        out = metrics["out_db_rejection"]
        print(f"{mode} complete={cov['completed']}/{cov['planned']} failed={cov['failed']} "
              f"missing={cov['missing']} in_db={acc['n']} Top1={format_rate(acc['top1'])} "
              f"Top3={format_rate(acc['top3'])} Top5={format_rate(acc['top5'])} MRR@5={acc['mrr']} "
              f"rejection={format_rate(out['rejection_rate_level4_5'])} "
              f"no_candidates={format_rate(out.get('no_candidate_rate'))}")

    paired = matched_records(loaded)
    subset = next(iter(paired.values()))
    paired_stats = {mode: evaluate_method(rows) for mode, rows in paired.items()} if subset else {}
    write_json(report / "matched_comparison.json", {
        "baseline_run": baseline.name, "agent_run": agent.name, "n_planned": len(peaks),
        "n_matched": len(subset), "matched_peak_ids": [r["peak_id"] for r in subset], "metrics": paired_stats,
    })
    print(f"Matched complete observations: {len(subset)}/{len(peaks)}")
    if "A1" in paired and "C3" in paired:
        cases = extract_poster_cases(paired["A1"], paired["C3"])
        write_json(report / "case_studies.json", cases)
    # Never put an incomplete pilot on the same figure as a full benchmark.
    if len(subset) == len(peaks):
        figures = generate_all_figures(summary, report / "figures")
        print(f"Saved {len(figures)} figures.")
    else:
        print("Partial or failed runs. See matched_comparison.json. Comparative figures withheld.")
    print(f"Report: {report}")


if __name__ == "__main__":
    main()
