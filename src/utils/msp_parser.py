"""Fast streaming parser for MassBank NIST-format MSP files."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

from src.utils.chemistry import extract_inchikey14, normalize_adduct

# Preferred environmental contaminant contributor codes in MassBank DB#
ENVIRONMENTAL_CONTRIBUTORS = {
    "Eawag",
    "UFZ",
    "LCSB",
    "Athens_Univ",
    "BGC_Munich",
    "Env_Canada",
    "UOEH",
    "UBA",
    "NILU",
    "KWR",
    "NIVA",
    "AU",
    "FIO",
    "Recetox",
    "ACES",
    "MPI",
    "BOKU",
}

HRMS_INSTRUMENT_KEYWORDS = (
    "ITFT",
    "QTOF",
    "ORBITRAP",
    "FT",
    "TOF",
    "Q-EXACTIVE",
    "EXACTIVE",
    "IMPACT",
    "TRIPLETOF",
    "SYNAPT",
    "TIMSTOF",
)

_DB_CONTRIB_RE = re.compile(r"^MSBNK-([A-Za-z0-9_]+)-")


def extract_contributor(db_id: str) -> str:
    """Extract contributor name from MassBank accession like 'MSBNK-Eawag-EA012345'."""
    m = _DB_CONTRIB_RE.match(db_id or "")
    return m.group(1) if m else "Unknown"


def is_hrms_record(rec: Dict[str, object]) -> bool:
    """Return True if the spectrum was acquired on a high-resolution MS instrument."""
    if rec.get("spectrum_type") not in ("MS2", "MS/MS"):
        return False
    if (rec.get("adduct"), rec.get("ion_mode")) in {
        ("[M+H]+", "NEGATIVE"), ("[M-H]-", "POSITIVE")
    }:
        return False
    inst_type = str(rec.get("instrument_type", "")).upper()
    inst = str(rec.get("instrument", "")).upper()
    combined = f"{inst_type} {inst}"
    # Reject obvious low-res / GC-EI / ion-trap-only records
    if "GC-EI" in combined or "EI-B" in combined or "LC-ESI-QQ" in inst_type or "LC-ESI-IT" == inst_type:
        return False
    return any(k in combined for k in HRMS_INSTRUMENT_KEYWORDS)


def clean_peaks(
    peaks: List[Tuple[float, float]],
    precursor_mz: Optional[float] = None,
    min_rel_intensity: float = 0.005,
    max_peaks: int = 150,
) -> List[List[float]]:
    """
    Normalize peak intensities to [0, 1000], drop tiny noise (<0.5% base peak),
    drop peaks > precursor_mz + 2.0 Da, and sort by ascending m/z.
    """
    if not peaks:
        return []
    filtered = []
    for mz, inten in peaks:
        if not math.isfinite(mz) or not math.isfinite(inten) or mz <= 0 or inten <= 0:
            continue
        if precursor_mz is not None and mz > precursor_mz + 2.0:
            continue
        filtered.append((float(mz), float(inten)))
    if not filtered:
        return []
    max_i = max(i for _, i in filtered)
    if max_i <= 0:
        return []
    kept = [(mz, i / max_i * 1000.0) for mz, i in filtered if (i / max_i) >= min_rel_intensity]
    if len(kept) > max_peaks:
        kept = sorted(kept, key=lambda x: x[1], reverse=True)[:max_peaks]
    kept.sort(key=lambda x: x[0])
    return [[round(mz, 5), round(i, 2)] for mz, i in kept]


def iter_massbank_nist_msp(msp_path: Path) -> Iterator[Dict[str, object]]:
    """Stream-parse MassBank_NISTformat.msp into structured Python dicts."""
    meta: Dict[str, str] = {}
    synonyms: List[str] = []
    peaks: List[Tuple[float, float]] = []
    reading_peaks = False

    def _build_record() -> Optional[Dict[str, object]]:
        if not meta or not peaks:
            return None
        db_id = meta.get("DB#", "").strip()
        name = meta.get("Name", "").strip()
        inchikey = meta.get("InChIKey", "").strip()
        inchikey14 = extract_inchikey14(inchikey)
        smiles = meta.get("SMILES", "").strip()
        formula = meta.get("Formula", "").strip()
        spec_type = meta.get("Spectrum_type", "").strip().upper()
        ion_mode = meta.get("Ion_mode", "").strip().upper()
        # Single-stage EI spectra often have no molecular precursor at all.
        precursor_type = meta.get("Precursor_type", "").strip()
        adduct = normalize_adduct(precursor_type, ion_mode) if precursor_type else ""

        try:
            precursor_mz = float(meta.get("PrecursorMZ", "0"))
        except ValueError:
            precursor_mz = 0.0
        try:
            exact_mass = float(meta.get("ExactMass", "0"))
        except ValueError:
            exact_mass = 0.0
        if not math.isfinite(precursor_mz) or not math.isfinite(exact_mass):
            return None

        return {
            "db_id": db_id,
            "contributor": extract_contributor(db_id),
            "name": name,
            "synonyms": synonyms[:3],
            "inchikey": inchikey,
            "inchikey14": inchikey14,
            "inchi": meta.get("InChI", "").strip(),
            "smiles": smiles,
            "formula": formula,
            "spectrum_type": spec_type,
            "ion_mode": ion_mode,
            "adduct": adduct,
            "precursor_mz": precursor_mz,
            "exact_mass": exact_mass,
            "instrument_type": meta.get("Instrument_type", "").strip(),
            "instrument": meta.get("Instrument", "").strip(),
            "collision_energy": meta.get("Collision_energy", "").strip(),
            "peaks": peaks,
        }

    with open(msp_path, "r", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                rec = _build_record()
                if rec is not None:
                    yield rec
                meta = {}
                synonyms = []
                peaks = []
                reading_peaks = False
                continue

            if reading_peaks:
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        peaks.append((float(parts[0]), float(parts[1])))
                        continue
                    except ValueError:
                        pass
                # Unexpected header inside peaks section -> flush and restart
                rec = _build_record()
                if rec is not None:
                    yield rec
                meta = {}
                synonyms = []
                peaks = []
                reading_peaks = False

            if ":" in line:
                key, val = line.split(":", 1)
                key = key.strip()
                val = val.strip()
                if key == "Synon":
                    synonyms.append(val)
                elif key.lower() == "num peaks":
                    reading_peaks = True
                else:
                    meta[key] = val

        rec = _build_record()
        if rec is not None:
            yield rec
