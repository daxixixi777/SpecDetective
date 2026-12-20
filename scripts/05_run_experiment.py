"""Run A1, A2, A3 or C1 with isolated checkpoints and one validated record per peak."""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from filelock import FileLock
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.agent.llm_client import DualAPIClient
from src.agent.spec_detective import run_c1_pure_llm, run_spec_detective
from src.config import load_api_config
from src.eval.metrics import evaluate_method
from src.experiments import Checkpoint, benchmark, format_rate, run_folder
from src.records import error_label, failed_record
from src.tools.pubchemlite_db import PubChemLiteDB
from src.tools.spectral_tool import SpectralAnalogSearcher


def run_pending(cp, cfg, mode, workers):
    if not cp.todo:
        return
    db = PubChemLiteDB()
    llm = DualAPIClient(config=cfg)
    searcher = None
    if mode in ("A1", "A2"):
        searcher = SpectralAnalogSearcher()
        searcher._ensure_loaded()

    def worker(peak):
        if mode == "C1":
            return run_c1_pure_llm(peak, llm, db)
        return run_spec_detective(peak, llm, db, analog_searcher=searcher, enable_analog=searcher is not None,
                                  enable_knowledge=mode != "A2", mode_name=mode)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(worker, p): p for p in cp.todo}
        for future in tqdm(as_completed(futures), total=len(futures), desc=mode):
            try:
                row = future.result()
            except Exception as exc:
                row = failed_record(futures[future], mode, error_label(exc))
            cp.add(row)
            cp.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=["C1", "A1", "A2", "A3"])
    parser.add_argument("--provider", choices=["tongji", "deepseek"])
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0, help="Independent stratified pilot run")
    parser.add_argument("--only-in-db", action="store_true")
    parser.add_argument("--fresh", action="store_true", help="Archive previous output and repeat all requests")
    args = parser.parse_args()
    cfg = load_api_config(provider_override=args.provider)
    workers = args.workers or cfg.max_workers
    if workers < 1:
        parser.error("At least one worker is required")
    peaks = benchmark(args.limit, args.only_in_db)
    folder = run_folder(peaks, cfg=cfg)
    with FileLock(str(folder / f"{args.mode}.lock"), timeout=0):
        cp = Checkpoint(folder, args.mode, peaks, args.fresh)
        print(f"{args.mode} | {cfg.provider} {cfg.model} | thinking enabled, effort={cfg.reasoning_effort}, "
              f"max_tokens={cfg.max_tokens} | pending={len(cp.todo)}/{len(peaks)} | {cp.path}")
        run_pending(cp, cfg, args.mode, workers)
        metrics = evaluate_method(list(cp.rows.values()), planned=peaks)
    print("Coverage", metrics["coverage"], "In-DB", metrics["in_db_accuracy"])
    print("Candidate provenance violation rate", format_rate(metrics["hallucination_rate"]))
    print("Out-of-DB", metrics["out_db_rejection"])
    print("Efficiency", metrics["efficiency"])
    if metrics["coverage"]["failed"]:
        raise SystemExit("Some peaks failed and can be resumed. See telemetry.error in the JSONL.")


if __name__ == "__main__":
    main()
