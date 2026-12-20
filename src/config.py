"""Centralized configuration for SpecDetective (谱探)."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# Project root: E:\MSagent
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)

# Raw downloaded data & tools
DATABASE_DIR = PROJECT_ROOT / "database"
MASSBANK_DIR = DATABASE_DIR / "MassBank"
PUBCHEMLITE_DIR = DATABASE_DIR / "PubChemLite"
TOOL_DIR = PROJECT_ROOT / "tool"

MASSBANK_NIST_MSP = MASSBANK_DIR / "MassBank_NISTformat.msp"
MASSBANK_RIKEN_MSP = MASSBANK_DIR / "MassBank_RIKENformat.msp"


def _find_latest_file(directory: Path, pattern: str) -> Path:
    matches = sorted(directory.glob(pattern))
    if not matches:
        return directory / pattern.replace("*", "latest")
    return matches[-1]


PUBCHEMLITE_CSV = _find_latest_file(PUBCHEMLITE_DIR, "PubChemLite_exposomics_*.csv")
METFRAG_JAR = _find_latest_file(TOOL_DIR / "MetFragCommandLine", "MetFragCommandLine-*.jar")

# Processed artifacts, caches, and results
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = PROJECT_ROOT / "cache"
METFRAG_CACHE_DIR = CACHE_DIR / "metfrag"
MSBUDDY_CACHE_DIR = CACHE_DIR / "msbuddy"
ANALOG_CACHE_DIR = CACHE_DIR / "analog"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

PUBCHEMLITE_SQLITE = DATA_DIR / "pubchemlite_v2.sqlite"
# Keep the frozen original benchmark intact. New sample sets use a named subdirectory.
BENCHMARK_NAME = os.getenv("MSAGENT_BENCHMARK", "").strip()
if BENCHMARK_NAME and (Path(BENCHMARK_NAME).name != BENCHMARK_NAME or BENCHMARK_NAME in (".", "..")):
    raise ValueError("MSAGENT_BENCHMARK must be a single folder name")
BENCHMARK_DIR = DATA_DIR / "benchmarks" / BENCHMARK_NAME if BENCHMARK_NAME else DATA_DIR
BENCHMARK_IN_DB_JSONL = BENCHMARK_DIR / "benchmark_in_db.jsonl"
BENCHMARK_OUT_DB_JSONL = BENCHMARK_DIR / "benchmark_out_db.jsonl"
BENCHMARK_SUMMARY_JSON = BENCHMARK_DIR / "benchmark_summary.json"
MASSBANK_REF_MSP = BENCHMARK_DIR / "massbank_reference.msp"
MASSBANK_REF_PKL = BENCHMARK_DIR / "massbank_reference.pkl"

# Ensure output directories exist
for _d in (DATA_DIR, CACHE_DIR, METFRAG_CACHE_DIR, MSBUDDY_CACHE_DIR, ANALOG_CACHE_DIR, RESULTS_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def find_java_executable() -> str:
    """Locate Java 17+ executable, prioritizing the project's local Conda env."""
    candidates = [
        PROJECT_ROOT / ".conda" / "Library" / "bin" / "java.exe",
        PROJECT_ROOT / ".conda" / "bin" / "java.exe",
        PROJECT_ROOT / ".conda" / "bin" / "java",
    ]
    for cand in candidates:
        if cand.exists():
            return str(cand)
    java_in_path = shutil.which("java")
    if java_in_path:
        return java_in_path
    return "java"


JAVA_EXE = find_java_executable()

# Mass spectrometry defaults
DEFAULT_MASS_TOL_PPM = 5.0
DEFAULT_FRAG_ABS_DA = 0.005
DEFAULT_FRAG_REL_PPM = 10.0
ANALOG_PRECURSOR_DIFF_MAX_DA = 150.0
AGENT_MAX_STEPS = 8
METFRAG_TOP_K_FOR_AGENT = 20
RANDOM_SEED = 42


@dataclass(frozen=True)
class APIConfig:
    provider: str
    base_url: str
    api_key: str
    model: str
    reasoning_effort: str
    temperature: float
    max_tokens: int
    timeout: int
    max_workers: int


def load_api_config(provider_override: Optional[str] = None) -> APIConfig:
    """Load active API provider configuration from .env / environment variables."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    provider = (provider_override or os.getenv("API_PROVIDER", "deepseek")).strip().lower()

    if provider == "tongji":
        base_url = os.getenv("TONGJI_BASE_URL", "https://agi.tongji.edu.cn/v1").strip()
        api_key = os.getenv("TONGJI_API_KEY", "").strip()
        model = os.getenv("TONGJI_MODEL", "DeepSeek-V4.1-Flash").strip()
    elif provider == "deepseek":
        base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip()
        api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
        model = os.getenv("DEEPSEEK_MODEL", "deepseek-flash").strip()
    else:
        raise ValueError(f"Unsupported API_PROVIDER: {provider}. Use 'tongji' or 'deepseek'.")

    reasoning_effort = os.getenv("REASONING_EFFORT", "max").strip().lower()
    if reasoning_effort != "max":
        raise ValueError("This experiment requires REASONING_EFFORT=max.")
    token_limit = int(os.getenv("MAX_TOKENS", "131072"))
    if not 1 <= token_limit <= 393216:
        raise ValueError("MAX_TOKENS must be between 1 and 393216.")

    return APIConfig(
        provider=provider,
        base_url=base_url,
        api_key=api_key,
        model=model,
        reasoning_effort=reasoning_effort,
        temperature=float(os.getenv("TEMPERATURE", "0.0")),
        max_tokens=token_limit,
        timeout=int(os.getenv("API_TIMEOUT", "900")),
        max_workers=int(os.getenv("MAX_WORKERS", "5")),
    )
