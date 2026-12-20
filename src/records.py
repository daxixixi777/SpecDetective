"""Shared peak identity and run status. Analytical confidence is never a failure code."""
from __future__ import annotations


def peak_metadata(peak: dict, mode: str) -> dict:
    return {
        "mode": mode, "peak_id": peak["peak_id"], "split": peak.get("split", "in_db"),
        "category": peak.get("category", "Unknown"), "ion_mode": peak.get("ion_mode"),
        "adduct": peak.get("adduct"), "precursor_mz": peak.get("precursor_mz"),
        "ground_truth": {k: peak.get(k) for k in ("name", "formula", "inchikey14", "inchikey", "smiles")},
    }


def error_label(exc: Exception) -> str:
    # SDK errors can include excerpts of requests, credentials and endpoint URLs.
    if type(exc).__module__.startswith(("openai", "httpx", "httpcore")):
        return f"{type(exc).__name__} (HTTP {getattr(exc, 'status_code', None)})"
    return f"{type(exc).__name__}: {str(exc)[:400]}"


def failed_record(peak: dict, mode: str, error: str) -> dict:
    return {
        **peak_metadata(peak, mode),
        "status": "failed",
        "prediction": {"schymanski_level": None, "predicted_formula": None,
                       "top5_candidates": [], "structure_abstained": None},
        "telemetry": {"error": error},
    }


def is_success(record: dict) -> bool:
    tel = record.get("telemetry", {})
    if tel.get("error") or tel.get("status", "ok") not in ("ok", "no_candidates"):
        return False
    if record.get("status") != "completed":
        # Only deterministic results can be interpreted safely without an explicit run status.
        return "status" not in record and record.get("mode") in ("C2", "C3") and tel.get("status") in ("ok", "no_candidates")
    if record.get("mode") in ("C2", "C3"):
        return True
    prediction = record.get("prediction") or {}
    level = prediction.get("schymanski_level")
    if level not in ("Level 2b", "Level 3", "Level 4", "Level 5"):
        return False
    if bool(prediction.get("top5_candidates")) != (level in ("Level 2b", "Level 3")):
        return False
    return bool(prediction.get("reasoning")) and bool(prediction.get("predicted_formula")) == (level != "Level 5")
