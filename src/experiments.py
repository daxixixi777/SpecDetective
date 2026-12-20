"""Shared benchmark selection, immutable run identity, and crash-safe checkpoints."""
from __future__ import annotations

import json
from collections import defaultdict, deque
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

from src.config import (BENCHMARK_IN_DB_JSONL, BENCHMARK_OUT_DB_JSONL, MASSBANK_REF_PKL,
                        METFRAG_JAR, PROJECT_ROOT, PUBCHEMLITE_SQLITE, RESULTS_DIR)
from src.eval.metrics import load_jsonl
from src.records import is_success
from src.utils.artifacts import atomic_write, digest, file_hash, write_json

FILES = {
    "C2": "C2_metfrag_frag.jsonl",
    "C3": "C3_metfrag_pubchemlite.jsonl",
    "C1": "C1_pure_llm.jsonl",
    "A1": "A1_full_agent.jsonl",
    "A2": "A2_ablation_no_knowledge.jsonl",
    "A3": "A3_ablation_no_analog.jsonl",
}


def benchmark(limit=0, only_in_db=False):
    inside = load_jsonl(BENCHMARK_IN_DB_JSONL)
    outside = [] if only_in_db else load_jsonl(BENCHMARK_OUT_DB_JSONL)
    peaks = inside + outside
    if not inside or (not only_in_db and not outside):
        raise ValueError("Missing benchmark split. Run step 01 or specify --only-in-db.")
    if limit < 0:
        raise ValueError("Negative --limit")
    if len({r["peak_id"] for r in peaks}) != len(peaks) or len({r["inchikey14"] for r in peaks}) != len(peaks):
        raise ValueError("Duplicate peak or structure in benchmark")
    if not limit or limit >= len(peaks):
        return peaks
    # Round-robin by category and polarity. Include a negative control early in pilot runs.
    groups = defaultdict(deque)
    for peak in peaks:
        groups[peak["category"], peak["ion_mode"]].append(peak)
    order = list(groups)
    if outside:
        order.insert(1, order.pop(order.index((outside[0]["category"], outside[0]["ion_mode"]))))
    selected = []
    while len(selected) < limit:
        for key in order:
            if groups[key]:
                selected.append(groups[key].popleft())
                if len(selected) == limit:
                    break
    return selected


def _sources(paths):
    return {p.relative_to(PROJECT_ROOT).as_posix(): file_hash(p) for p in sorted(paths)}


def run_folder(peaks: list[dict], ppm=5.0, cfg=None) -> Path:
    """Baseline identity does not depend on provider credentials or inference settings."""
    src, scripts = PROJECT_ROOT / "src", PROJECT_ROOT / "scripts"
    shared = [src / "config.py", src / "records.py", src / "experiments.py",
              *src.glob("tools/*.py"), *src.glob("utils/*.py")]
    shared_manifest = {
        "schema": 2, "peak_ids": [p["peak_id"] for p in peaks], "peak_digest": digest(peaks),
        "database": file_hash(PUBCHEMLITE_SQLITE), "jar": file_hash(METFRAG_JAR),
        "reference": file_hash(MASSBANK_REF_PKL), "source": _sources(shared),
        "packages": {name: version(name) for name in ("msbuddy", "matchms", "rdkit", "numpy")},
    }
    parent = RESULTS_DIR / "v2" / f"n{len(peaks)}-{digest(shared_manifest)[:16]}"
    if cfg is None:
        method = {"ppm": float(ppm), "runner": file_hash(scripts / "04_run_baselines_c2_c3.py")}
        name = "baseline"
    else:
        from src.tools.method_library import fingerprint
        method = {
            "provider": cfg.provider, "endpoint_digest": digest(cfg.base_url), "model": cfg.model,
            "thinking": "enabled", "effort": cfg.reasoning_effort, "max_tokens": cfg.max_tokens,
            "timeout": cfg.timeout, "sdk": version("openai"), "pydantic": version("pydantic"),
            "source": _sources([*src.glob("agent/*.py"), scripts / "05_run_experiment.py"]),
            "method_library": fingerprint(),
        }
        name = cfg.provider
    folder = parent / f"{name}-{digest(method)[:16]}"
    manifest = {"shared": shared_manifest, "method": method}
    dest = folder / "manifest.json"
    if not dest.exists():
        write_json(dest, manifest)
    elif json.loads(dest.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Run fingerprint collision")
    return folder


def read_records(folder: Path, mode: str, peaks: list[dict]) -> list[dict]:
    rows = load_jsonl(folder / FILES[mode])
    planned = {p["peak_id"]: p for p in peaks}
    if len({r["peak_id"] for r in rows}) != len(rows):
        raise ValueError(f"Duplicate records for {mode}")
    for r in rows:
        p = planned.get(r["peak_id"])
        if (not p or r.get("mode") != mode or r.get("run_id") != folder.name
                or r["split"] != p["split"] or r["ground_truth"]["inchikey14"] != p["inchikey14"]):
            raise ValueError(f"Unexpected benchmark or configuration in {mode}")
    return rows


class Checkpoint:
    """Keep earlier attempts for review and atomically replace only the current snapshot."""

    def __init__(self, folder: Path, mode: str, peaks: list[dict], fresh=False):
        self.path = folder / FILES[mode]
        self.order = [p["peak_id"] for p in peaks]
        previous = read_records(folder, mode, peaks)
        self.rows = {} if fresh else {r["peak_id"]: r for r in previous}
        self.todo = [p for p in peaks if not is_success(self.rows.get(p["peak_id"], {}))]
        if self.todo and previous:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            atomic_write(folder / "history" / f"{stamp}_{self.path.name}", self.path.read_bytes())

    def add(self, record: dict):
        self.rows[record["peak_id"]] = {**record, "run_id": self.path.parent.name}

    def save(self):
        payload = "".join(json.dumps(self.rows[k], ensure_ascii=False, allow_nan=False) + "\n"
                          for k in self.order if k in self.rows)
        atomic_write(self.path, payload)


def format_rate(value):
    return "N/A" if value is None else f"{value:.1%}"
