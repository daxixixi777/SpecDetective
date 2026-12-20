"""Build external wastewater PFAS validation assets from E:\\MSagent\\test\\Appendix 1.xlsx.

Generates:
1. Single-peak UTF-8 .txt files (ready for Web UI import or scripts/07_demo_single_peak.py)
   under E:\\MSagent\\test\\extracted_peaks\\:
   - tier1_seeds/           : 6 unique (8 spectra) Round=1 library-matched wastewater PFAS seeds
   - tier2_out_of_pcl/      : 26 strictly 0-PubChemLite (±5 ppm) [M-H]- wastewater spectra
   - tier3_featured_decoys/ : Peak_4734 + 15 rich-fragment decoy/ambiguity wastewater spectra
   - tier4_ms1_and_library.json : 23 authentic PFAS standards (Table_S5 + Table_S12 MS1 data)
   - manifest.json          : structured index + copy-paste CLI commands

2. Isolated batch benchmark under E:\\MSagent\\data\\benchmarks\\wastewater_pfas\\:
   - benchmark_in_db.jsonl  : 6 unique Round=1 seeds (all in PubChemLite, zero leakage vs MassBank ref)
   - benchmark_out_db.jsonl : 26 strictly 0-PubChemLite (±5 ppm) [M-H]- wastewater spectra
   - massbank_reference.pkl : copied from E:\\MSagent\\data\\massbank_reference.pkl
   - benchmark_summary.json : provenance and validation metadata

Usage:
    E:\\MSagent\\.conda\\python.exe scripts/11_prepare_wastewater_validation.py
"""
from __future__ import annotations

import json
import pickle
import re
import shutil
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.inchi import MolToInchiKey

from src.config import DATA_DIR
from src.tools.pubchemlite_db import PubChemLiteDB
from src.utils.artifacts import atomic_write, write_json
from src.utils.chemistry import PROTON_MASS, detect_spectral_cues, precursor_to_neutral_mass
from src.utils.msp_parser import clean_peaks
from src.utils.routing import parse_peak_lines, validate_hrms_peak

DEFAULT_XLSX = PROJECT_ROOT / "test" / "Appendix 1.xlsx"
OUT_PEAKS_DIR = PROJECT_ROOT / "test" / "extracted_peaks"
BENCH_NAME = "wastewater_pfas"
BENCH_DIR = DATA_DIR / "benchmarks" / BENCH_NAME
BASE_REF_PKL = DATA_DIR / "massbank_reference.pkl"

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def _col_idx(ref: str) -> int:
    letters = re.match(r"[A-Z]+", ref).group(0)
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def _read_xlsx_sheets(xlsx_path: Path) -> Dict[str, List[List[str]]]:
    if not xlsx_path.is_file():
        raise FileNotFoundError(f"Workbook not found: {xlsx_path}")
    with zipfile.ZipFile(xlsx_path) as xz:
        shared: List[str] = []
        if "xl/sharedStrings.xml" in xz.namelist():
            root = ET.fromstring(xz.read("xl/sharedStrings.xml"))
            for si in root.findall("m:si", NS):
                shared.append(
                    "".join(
                        t.text or ""
                        for t in si.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")
                    )
                )
        wb = ET.fromstring(xz.read("xl/workbook.xml"))
        rels = ET.fromstring(xz.read("xl/_rels/workbook.xml.rels"))
        rel_map = {el.attrib["Id"]: el.attrib["Target"] for el in rels}
        sheets: Dict[str, List[List[str]]] = {}
        for sh in wb.findall(".//m:sheet", NS):
            name = sh.attrib["name"]
            rid = sh.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
            target = rel_map[rid].lstrip("/")
            if not target.startswith("xl/"):
                target = "xl/" + target
            sroot = ET.fromstring(xz.read(target))
            rows: List[List[str]] = []
            for r in sroot.findall(".//m:sheetData/m:row", NS):
                vals: Dict[int, str] = {}
                for c in r.findall("m:c", NS):
                    ref = c.attrib.get("r", "")
                    t = c.attrib.get("t", "")
                    v = c.find("m:v", NS)
                    isel = c.find("m:is", NS)
                    if t == "s" and v is not None:
                        val = shared[int(v.text)]
                    elif t == "inlineStr" and isel is not None:
                        val = "".join(
                            x.text or ""
                            for x in isel.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")
                        )
                    elif v is not None:
                        val = v.text or ""
                    else:
                        val = ""
                    val = val.strip()
                    if val != "":
                        vals[_col_idx(ref)] = val
                if vals:
                    rows.append([vals.get(i, "") for i in range(max(vals) + 1)])
            sheets[name] = rows
    return sheets


def _parse_spectrum_string(text: str) -> List[Tuple[float, float]]:
    pairs: List[Tuple[float, float]] = []
    for tok in (text or "").split():
        if ":" not in tok:
            continue
        a, b = tok.split(":", 1)
        try:
            mz = float(a)
            inten = float(b)
        except ValueError:
            continue
        if mz > 0 and inten > 0:
            pairs.append((mz, inten))
    return pairs


def _write_peak_txt(path: Path, header_lines: List[str], peaks: List[List[float]], precursor_mz: float) -> None:
    lines = [f"# {h}" for h in header_lines]
    lines.extend(f"{mz:.5f} {inten:.2f}" for mz, inten in peaks)
    # Self-check every generated .txt against the strict HRMS/MS parser before writing.
    parsed = parse_peak_lines(lines, precursor_mz)
    validate_hrms_peak(
        {
            "precursor_mz": precursor_mz,
            "adduct": "[M-H]-",
            "ion_mode": "NEGATIVE",
            "instrument_type": "LC-ESI-Orbitrap",
            "peaks": parsed,
        }
    )
    atomic_write(path, "\n".join(lines) + "\n")


def _extract_tier1_seeds(sheets: Dict[str, List[List[str]]], db: PubChemLiteDB) -> List[Dict[str, Any]]:
    seen_pairs: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for sname in ("Table_S15", "Table_S16"):
        rows = sheets[sname]
        hdr = rows[1]
        r_col = hdr.index("Round")
        rsmi_col = next(i for i, h in enumerate(hdr) if h.lower() == "reference smiles")
        rms2_col = next(i for i, h in enumerate(hdr) if h.lower().startswith("reference msms"))
        for r in rows[2:]:
            if len(r) <= rms2_col or r[r_col] != "1" or not r[rsmi_col] or not r[rms2_col]:
                continue
            smi = r[rsmi_col]
            spec = r[rms2_col]
            key = (smi, spec[:80])
            if key not in seen_pairs:
                seen_pairs[key] = {"smiles": smi, "spec_str": spec, "source_table": sname}

    seeds: List[Dict[str, Any]] = []
    with rdBase.BlockLogs():
        for idx, item in enumerate(seen_pairs.values(), 1):
            mol = Chem.MolFromSmiles(item["smiles"])
            if mol is None:
                continue
            exact = float(Descriptors.ExactMolWt(mol))
            formula = rdMolDescriptors.CalcMolFormula(mol)
            inchikey = MolToInchiKey(mol)
            ik14 = inchikey[:14]
            precursor_mz = round(exact - PROTON_MASS, 5)
            cleaned = clean_peaks(
                _parse_spectrum_string(item["spec_str"]),
                precursor_mz=precursor_mz,
                min_rel_intensity=0.001,
                max_peaks=150,
            )
            pcl_row = db.get_by_first_block(ik14)
            if not pcl_row:
                continue
            peak = {
                "peak_id": f"WW_SEED_{idx:02d}_{ik14}",
                "split": "in_db",
                "category": "PFAS",
                "db_id": f"ES5C07495_R1_SEED_{idx:02d}",
                "contributor": "ES5C07495_Wastewater",
                "name": pcl_row["CompoundName"],
                "formula": pcl_row["MolecularFormula"],
                "inchikey": pcl_row["InChIKey"],
                "inchikey14": ik14,
                "smiles": pcl_row["SMILES"],
                "pubchemlite_cid": pcl_row["Identifier"],
                "is_pfas": bool(pcl_row["IsPFAS"]),
                "norman_sle": int(pcl_row.get("NORMANSLE") or 0),
                "ion_mode": "NEGATIVE",
                "adduct": "[M-H]-",
                "precursor_mz": precursor_mz,
                "neutral_mass": round(precursor_to_neutral_mass(precursor_mz, "[M-H]-"), 5),
                "instrument_type": "LC-ESI-Orbitrap",
                "collision_energy": "NCE 20/40/60",
                "peaks": cleaned,
                "precursor_note": "Theoretical [M-H]- m/z from Round-1 Reference SMILES; spectrum is measured wastewater MS/MS.",
                "source_table": item["source_table"],
            }
            validate_hrms_peak(peak)
            seeds.append(peak)
    return seeds


def _extract_wastewater_features(
    sheets: Dict[str, List[List[str]]], db: PubChemLiteDB
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return (tier2_out_of_pcl, tier3_decoy_candidates) across Table_S13/S15/S16."""
    out_of_pcl: List[Dict[str, Any]] = []
    decoys: List[Dict[str, Any]] = []
    seen_global: set[Tuple[str, str]] = set()

    for sname in ("Table_S13", "Table_S15", "Table_S16"):
        rows = sheets[sname]
        hdr = rows[1]
        id_col = next(i for i, h in enumerate(hdr) if "peak" in h.lower())
        mz_col = next(i for i, h in enumerate(hdr) if "precursor" in h.lower())
        ms2_col = next(i for i, h in enumerate(hdr) if h.lower().startswith("msms"))
        add_col = next((i for i, h in enumerate(hdr) if "adduct" in h.lower()), None)
        rt_col = next((i for i, h in enumerate(hdr) if h.lower().startswith("rt")), None)
        top_col = next((i for i, h in enumerate(hdr) if "top-ranked" in h.lower() or "all possible" in h.lower()), None)
        cg_col = next((i for i, h in enumerate(hdr) if "max. cg" in h.lower()), None)
        short_tag = sname.split("_")[-1]

        for r in rows[2:]:
            if len(r) <= mz_col or not r[mz_col]:
                continue
            pid = r[id_col].strip()
            if (sname, pid) in seen_global:
                continue
            seen_global.add((sname, pid))
            adduct = r[add_col].strip() if (add_col is not None and len(r) > add_col) else "[M-H]-"
            if adduct != "[M-H]-":
                continue
            try:
                mz = round(float(r[mz_col]), 5)
            except ValueError:
                continue
            pairs = _parse_spectrum_string(r[ms2_col] if len(r) > ms2_col else "")
            cleaned = clean_peaks(pairs, precursor_mz=mz, min_rel_intensity=0.001, max_peaks=150)
            if not cleaned:
                continue
            probe = {
                "precursor_mz": mz,
                "adduct": "[M-H]-",
                "ion_mode": "NEGATIVE",
                "instrument_type": "LC-ESI-Orbitrap",
                "collision_energy": "NCE 20/40/60",
                "peaks": cleaned,
            }
            try:
                validate_hrms_peak(probe)
            except ValueError:
                continue

            pcl_cands = db.search_by_precursor(mz, "[M-H]-", ppm=5.0, max_candidates=100)
            strong_frags = [p for p in cleaned if p[0] < mz - 0.05 and p[1] >= 10.0]
            cues = detect_spectral_cues(mz, "[M-H]-", cleaned)
            paper_top_smi = ""
            if top_col is not None and len(r) > top_col and r[top_col]:
                raw_top = r[top_col]
                paper_top_smi = raw_top.split(":")[0].split()[0] if ":" in raw_top else raw_top.strip()
            paper_top_formula = ""
            with rdBase.BlockLogs():
                mol = Chem.MolFromSmiles(paper_top_smi) if paper_top_smi else None
                if mol is not None:
                    paper_top_formula = rdMolDescriptors.CalcMolFormula(mol)
            cg_val: Optional[float] = None
            if cg_col is not None and len(r) > cg_col and r[cg_col]:
                try:
                    cg_val = float(r[cg_col])
                except ValueError:
                    pass
            rt_val = r[rt_col] if (rt_col is not None and len(r) > rt_col) else ""

            rec = {
                "source_table": sname,
                "short_tag": short_tag,
                "source_peak_id": pid,
                "peak_id": f"WW_{short_tag}_P{pid}",
                "precursor_mz": mz,
                "neutral_mass": round(precursor_to_neutral_mass(mz, "[M-H]-"), 5),
                "adduct": "[M-H]-",
                "ion_mode": "NEGATIVE",
                "instrument_type": "LC-ESI-Orbitrap",
                "collision_energy": "NCE 20/40/60",
                "rt_min": rt_val,
                "peaks": cleaned,
                "strong_frag_count": len(strong_frags),
                "pcl_5ppm_count": len(pcl_cands),
                "pfas_cues": [x["ion"] for x in cues["pfas_diagnostic_fragments"]],
                "paper_top1_smiles": paper_top_smi,
                "paper_top1_formula": paper_top_formula,
                "paper_max_cg": cg_val,
            }
            if len(pcl_cands) == 0:
                out_of_pcl.append(rec)
            else:
                decoys.append(rec)
    return out_of_pcl, decoys


def _extract_tier4_standards(sheets: Dict[str, List[List[str]]]) -> Dict[str, Any]:
    s5 = sheets["Table_S5"]
    standards: List[Dict[str, Any]] = []
    for r in s5[2:]:
        if len(r) < 6:
            continue
        standards.append(
            {
                "name": r[0],
                "cas": r[1],
                "abbreviation": r[2],
                "smiles": r[3],
                "formula": r[4].strip(),
                "theoretical_mz_neg": float(r[5]),
                "adduct": "[M-H]-",
            }
        )
    s12 = sheets["Table_S12"]
    spiked_obs: List[Dict[str, Any]] = []
    current_sample = ""
    for r in s12[2:]:
        if len(r) < 5:
            continue
        if r[0]:
            current_sample = r[0]
        try:
            obs_mz = float(r[3])
        except ValueError:
            continue
        spiked_obs.append(
            {
                "sample": current_sample,
                "target": r[1],
                "peak_id": r[2],
                "observed_mz": round(obs_mz, 5),
                "rt_min": r[4],
                "paper_rank": r[7] if len(r) > 7 else "",
            }
        )
    return {
        "note": "MS1-only validation for hrms-ms1 and library routes (no MS/MS fragment list in Table_S12).",
        "standards_count": len(standards),
        "standards": standards,
        "spiked_observations_count": len(spiked_obs),
        "spiked_observations": spiked_obs,
    }


def main() -> None:
    db = PubChemLiteDB()
    sheets = _read_xlsx_sheets(DEFAULT_XLSX)

    # 1. Extract all tiers
    all_seeds = _extract_tier1_seeds(sheets, db)
    tier2_out, all_decoys = _extract_wastewater_features(sheets, db)
    tier4 = _extract_tier4_standards(sheets)

    # Deduplicate Tier-1 seeds by InChIKey-14 for benchmark_in_db.jsonl (keep richest spectrum)
    best_seed_by_ik14: Dict[str, Dict[str, Any]] = {}
    for s in all_seeds:
        prev = best_seed_by_ik14.get(s["inchikey14"])
        if prev is None or len(s["peaks"]) > len(prev["peaks"]):
            best_seed_by_ik14[s["inchikey14"]] = s
    unique_seeds = list(best_seed_by_ik14.values())

    # Verify zero leakage against base MassBank reference library
    with BASE_REF_PKL.open("rb") as fh:
        ref_ik14s = {r["inchikey14"] for r in pickle.load(fh)}
    overlap = {s["inchikey14"] for s in unique_seeds} & ref_ik14s
    if overlap:
        raise RuntimeError(f"Unexpected MassBank reference overlap: {overlap}")

    # Select Tier-3 featured decoy cases: Peak_4734 first + top rich-fragment cases from S13/S15/S16
    featured_decoys: List[Dict[str, Any]] = []
    p4734 = next((d for d in all_decoys if d["source_table"] == "Table_S13" and d["source_peak_id"] == "4734"), None)
    if p4734:
        featured_decoys.append(p4734)
    s13_high_cg = sorted(
        [d for d in all_decoys if d["source_table"] == "Table_S13" and d["source_peak_id"] != "4734" and d["strong_frag_count"] >= 10],
        key=lambda x: (-(x["paper_max_cg"] or 0.0), -x["strong_frag_count"]),
    )[:7]
    s15_rich = sorted(
        [d for d in all_decoys if d["source_table"] == "Table_S15" and d["strong_frag_count"] >= 10],
        key=lambda x: -x["strong_frag_count"],
    )[:4]
    s16_rich = sorted(
        [d for d in all_decoys if d["source_table"] == "Table_S16" and d["strong_frag_count"] >= 10],
        key=lambda x: -x["strong_frag_count"],
    )[:4]
    featured_decoys.extend(s13_high_cg + s15_rich + s16_rich)

    # 2. Write single-peak .txt files
    t1_dir = OUT_PEAKS_DIR / "tier1_seeds"
    t2_dir = OUT_PEAKS_DIR / "tier2_out_of_pcl"
    t3_dir = OUT_PEAKS_DIR / "tier3_featured_decoys"
    for d in (t1_dir, t2_dir, t3_dir):
        d.mkdir(parents=True, exist_ok=True)

    manifest_entries: Dict[str, List[Dict[str, Any]]] = {"tier1_seeds": [], "tier2_out_of_pcl": [], "tier3_featured_decoys": []}

    for s in all_seeds:
        fname = f"{s['peak_id']}_{s['formula']}.txt"
        fpath = t1_dir / fname
        _write_peak_txt(
            fpath,
            [
                f"Tier 1 Seed ({s['source_table']} Round=1) | Formula: {s['formula']} | CID: {s['pubchemlite_cid']}",
                f"Precursor: {s['precursor_mz']} [M-H]- | InChIKey14: {s['inchikey14']}",
                "Columns: fragment_mz normalized_intensity",
            ],
            s["peaks"],
            s["precursor_mz"],
        )
        rel = fpath.relative_to(PROJECT_ROOT).as_posix()
        manifest_entries["tier1_seeds"].append(
            {
                "peak_id": s["peak_id"],
                "file": rel,
                "precursor_mz": s["precursor_mz"],
                "adduct": "[M-H]-",
                "name": s["name"],
                "formula": s["formula"],
                "inchikey14": s["inchikey14"],
                "pubchemlite_cid": s["pubchemlite_cid"],
                "n_peaks": len(s["peaks"]),
                "in_batch_benchmark": best_seed_by_ik14[s["inchikey14"]]["peak_id"] == s["peak_id"],
                "cli_offline": (
                    f'& .\\.conda\\python.exe scripts/07_demo_single_peak.py '
                    f'--mz {s["precursor_mz"]} --adduct "[M-H]-" '
                    f'--instrument-type "LC-ESI-Orbitrap" --collision-energy "NCE 20/40/60" '
                    f'--peaks-file "{rel}" --offline'
                ),
            }
        )

    out_db_records: List[Dict[str, Any]] = []
    for idx, item in enumerate(tier2_out, 1):
        fname = f"{item['peak_id']}_mz{item['precursor_mz']:.4f}.txt"
        fpath = t2_dir / fname
        _write_peak_txt(
            fpath,
            [
                f"Tier 2 Out-of-PubChemLite ({item['source_table']} Peak {item['source_peak_id']})",
                f"Precursor: {item['precursor_mz']} [M-H]- | PubChemLite 5ppm hits: 0",
                "Columns: fragment_mz normalized_intensity",
            ],
            item["peaks"],
            item["precursor_mz"],
        )
        rel = fpath.relative_to(PROJECT_ROOT).as_posix()
        placeholder_ik14 = f"WWOUT{idx:09d}"
        if db.get_by_first_block(placeholder_ik14) is not None:
            raise RuntimeError("Placeholder collision")
        out_db_records.append(
            {
                "peak_id": f"WW_OUT_{idx:02d}_{item['short_tag']}_P{item['source_peak_id']}",
                "split": "out_db",
                "category": "OutOfDB_Unknown",
                "db_id": f"ES5C07495_{item['short_tag']}_P{item['source_peak_id']}",
                "contributor": "ES5C07495_Wastewater",
                "name": f"Unconfirmed_Wastewater_PFAS_{item['short_tag']}_P{item['source_peak_id']}",
                "formula": "",
                "inchikey": "",
                "inchikey14": placeholder_ik14,
                "smiles": "",
                "ion_mode": "NEGATIVE",
                "adduct": "[M-H]-",
                "precursor_mz": item["precursor_mz"],
                "neutral_mass": item["neutral_mass"],
                "instrument_type": "LC-ESI-Orbitrap",
                "collision_energy": "NCE 20/40/60",
                "peaks": item["peaks"],
                "paper_top1_formula": item["paper_top1_formula"],
                "paper_top1_smiles": item["paper_top1_smiles"],
                "source_table": item["source_table"],
                "source_peak_id": item["source_peak_id"],
            }
        )
        manifest_entries["tier2_out_of_pcl"].append(
            {
                "peak_id": item["peak_id"],
                "file": rel,
                "precursor_mz": item["precursor_mz"],
                "adduct": "[M-H]-",
                "n_peaks": len(item["peaks"]),
                "strong_frag_count": item["strong_frag_count"],
                "pfas_cues": item["pfas_cues"],
                "paper_top1_formula": item["paper_top1_formula"],
            }
        )

    for item in featured_decoys:
        fname = f"{item['peak_id']}_mz{item['precursor_mz']:.4f}.txt"
        fpath = t3_dir / fname
        _write_peak_txt(
            fpath,
            [
                f"Tier 3 Decoy/Ambiguity ({item['source_table']} Peak {item['source_peak_id']})",
                f"Precursor: {item['precursor_mz']} [M-H]- | PubChemLite 5ppm hits: {item['pcl_5ppm_count']}",
                "Columns: fragment_mz normalized_intensity",
            ],
            item["peaks"],
            item["precursor_mz"],
        )
        rel = fpath.relative_to(PROJECT_ROOT).as_posix()
        manifest_entries["tier3_featured_decoys"].append(
            {
                "peak_id": item["peak_id"],
                "file": rel,
                "precursor_mz": item["precursor_mz"],
                "adduct": "[M-H]-",
                "n_peaks": len(item["peaks"]),
                "strong_frag_count": item["strong_frag_count"],
                "pcl_5ppm_count": item["pcl_5ppm_count"],
                "pfas_cues": item["pfas_cues"],
                "paper_top1_formula": item["paper_top1_formula"],
                "paper_max_cg": item["paper_max_cg"],
                "cli_offline": (
                    f'& .\\.conda\\python.exe scripts/07_demo_single_peak.py '
                    f'--mz {item["precursor_mz"]} --adduct "[M-H]-" '
                    f'--instrument-type "LC-ESI-Orbitrap" --collision-energy "NCE 20/40/60" '
                    f'--peaks-file "{rel}" --offline'
                ),
            }
        )

    write_json(OUT_PEAKS_DIR / "tier4_ms1_and_library.json", tier4)
    write_json(OUT_PEAKS_DIR / "manifest.json", manifest_entries)

    # 3. Write isolated batch benchmark under data/benchmarks/wastewater_pfas/
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    in_jsonl = "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in unique_seeds)
    out_jsonl = "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in out_db_records)
    atomic_write(BENCH_DIR / "benchmark_in_db.jsonl", in_jsonl)
    atomic_write(BENCH_DIR / "benchmark_out_db.jsonl", out_jsonl)

    dest_ref = BENCH_DIR / "massbank_reference.pkl"
    if not dest_ref.exists() or dest_ref.stat().st_size != BASE_REF_PKL.stat().st_size:
        shutil.copy2(BASE_REF_PKL, dest_ref)

    summary = {
        "benchmark_name": BENCH_NAME,
        "source_workbook": str(DEFAULT_XLSX),
        "source_doi": "10.1021/acs.est.5c07495",
        "benchmark_in_db_count": len(unique_seeds),
        "benchmark_out_db_count": len(out_db_records),
        "total_peaks": len(unique_seeds) + len(out_db_records),
        "massbank_ref_overlap_count": 0,
        "notes": [
            "in_db contains 6 unique Round=1 wastewater PFAS seeds (library-matched in APP-ID, all present in PubChemLite, zero overlap with MassBank reference library).",
            "in_db precursor_mz is theoretical [M-H]- m/z derived from Reference SMILES; MS/MS spectra are real wastewater measurements.",
            "out_db contains 26 [M-H]- wastewater PFAS spectra with 0 PubChemLite hits at ±5 ppm (unconfirmed Level 4 features; use for out-of-DB rejection and anti-hallucination validation).",
        ],
    }
    write_json(BENCH_DIR / "benchmark_summary.json", summary)

    print(f"Extracted single-peak files -> {OUT_PEAKS_DIR}")
    print(f"  tier1_seeds          : {len(all_seeds)} files ({len(unique_seeds)} unique InChIKey-14)")
    print(f"  tier2_out_of_pcl     : {len(tier2_out)} files")
    print(f"  tier3_featured_decoys: {len(featured_decoys)} files (incl. Peak_4734)")
    print(f"  tier4_ms1_and_library: {tier4['standards_count']} standards, {tier4['spiked_observations_count']} MS1 obs")
    print(f"Built isolated benchmark -> {BENCH_DIR}")
    print(f"  benchmark_in_db.jsonl : {len(unique_seeds)} peaks")
    print(f"  benchmark_out_db.jsonl: {len(out_db_records)} peaks")
    print(f"  massbank_reference.pkl: copied (0 overlap with in_db seeds)")


if __name__ == "__main__":
    main()
