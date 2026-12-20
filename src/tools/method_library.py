"""Source-linked method metadata, independent of measured spectra and ranking."""
from __future__ import annotations

import re
from collections import defaultdict
from functools import lru_cache

from src.tools import method_screen as ms

_TABLES = ("LC_MS_MSMS_Reference_Ready", "GC_MS_MSMS_Reference_Ready")
KEY = re.compile(r"[A-Z]{14}-[A-Z]{10}-[A-Z]")
CREDIT = "Zhou & Xiong · V3.1-RC3 · CC BY 4.0 · 10.57760/sciencedb.msdc.00077"
NOTE = "文献条件仅供复核。未据此加分、推断样品检出或排除其他结构。不同方法的保留时间与碰撞能不可直接套用。"


def installed():
    return (ms._PACKAGE / "validation/RELEASE_MANIFEST.json").is_file()


def fingerprint():
    if not installed():
        return {"available": False}
    return {"release": ms._RELEASE, "sha256": dict(zip(
        ("manifest", "source_index", *_TABLES), ms._version_key(*_TABLES), strict=True))}


def _field_map(r, platform, source):
    return {
        "record_id": r["Record_ID"], "platform": platform, "inchikey": r["InChIKey"],
        "name": r["Molecular Entity Name"], "abbreviation": r["Abbreviation"],
        "cas": r["CAS Registry Number"], "formula": r["Molecular Formula"],
        "source_key": r["Source_Key"], "source_group": source["Canonical_Source_Group_ID"] or r["Source_Key"],
        "citation": source["Source_Citation"], "doi": source["DOI"],
        "level": r["MS Level"], "mode": r["Acquisition Mode"], "source": r["Ion Source Type"],
        "polarity": ms._polarity(r) if platform == "LC" else None, "adduct": r["Adduct Type"],
        "selected": r["Selected Ion m/z"], "characteristic": r["Characteristic m/z"],
        "ce": r["Collision Energy"], "rt": r["Retention Time"], "column": r["Column Name"],
        "instrument": r["Instrument Model"], "matrix": r["Sample Type"],
        "quality": r["Quality Rating"], "identity_qc": r["Identity_QC_Status"],
        "granularity": r["Detection_Channel_Granularity_Status"],
    }


@lru_cache(maxsize=1)
def _build(signature):
    hashes = ms._release_files()
    sources = {s["Source_Key"]: s for s in ms._read_table("Source_Index", hashes)}
    by_key = defaultdict(list)
    by_identity = defaultdict(list)
    counts = {}
    for name in _TABLES:
        platform = name[:2]
        count = 0
        for r in ms._read_table(name, hashes):
            if (not KEY.fullmatch(r["InChIKey"]) or not r["Source_Key"] or r["Source_Key"] not in sources
                    or r["Identity_QC_Status"] != "PASS_NO_BLOCKING_CONFLICT_DETECTED"
                    or r["Identity_Specificity_Status"] != ms._CLEAN
                    or r["Acquisition_Semantics_Status"] != ms._CLEAN):
                continue
            v = _field_map(r, platform, sources[r["Source_Key"]])
            by_key[v["inchikey"]].append(v)
            ident = (v["inchikey"], v["cas"], v["name"], v["abbreviation"], v["formula"])
            by_identity[ident].append(v)
            count += 1
        counts[platform] = count
    return dict(by_key), dict(by_identity), counts


def _index():
    return _build(ms._version_key(*_TABLES))


def stats():
    by_key, _, counts = _index()
    return {"release": ms._RELEASE, "eligible_rows": counts.copy(), "distinct_full_keys": len(by_key),
            "credit": CREDIT}


def _context(rec, context):
    """Only compare annotated fields, never compare a nominal channel with HRMS ppm."""
    instrument = str(context.get("instrument_type") or "").upper()
    tokens = set(re.findall("[A-Z]+", instrument))
    platform = next((p for p in ("LC", "GC") if p in tokens), None)
    source = next((p for p in ms._SOURCES if p in tokens), None)
    differences = []
    if platform and platform != rec["platform"]:
        differences.append("平台")
    if source and rec["source"] and rec["source"] not in ms._SOURCES[source]:
        differences.append("离子源")
    polarity = str(context.get("ion_mode") or "").lower()
    if polarity and rec["polarity"] and polarity != rec["polarity"]:
        differences.append("极性")
    adduct = context.get("adduct")
    if adduct and rec["adduct"] and ms._adduct(adduct) != ms._adduct(rec["adduct"]):
        differences.append("加合物")
    if differences:
        return "、".join(differences) + "不同"
    if (platform == "LC" and source and rec["source"] and polarity and rec["polarity"]
            and adduct and rec["adduct"]):
        return "平台、离子源、极性与加合物相符"
    return "条件待核对"


def _summarize(records, context=None, limit=8):
    rows = [{**rec, "context": _context(rec, context or {})} for rec in records]
    rows.sort(key=lambda r: (r["context"].endswith("不同"), r["context"] == "条件待核对",
                             r["mode"] not in ms._MRM, r["record_id"]))
    return {"record_count": len(rows), "source_count": len({r["source_group"] for r in rows}),
            "truncated": len(rows) > limit, "records": rows[:limit]}


def lookup_candidates(candidates, context=None, limit=8):
    """Look up exact full keys only. Never register new candidate identifiers."""
    by_key, _, _ = _index()
    results = []
    for c in candidates:
        key = c.get("inchikey", "")
        rows = by_key.get(key, ())
        results.append({"identifier": c["identifier"], "inchikey": key,
                        "status": "linked" if rows else ("no_record" if KEY.fullmatch(key or "") else "no_full_key"),
                        **_summarize(rows, context, limit)})
    return {"tool": "lookup_pollutant_methods", "credit": CREDIT, "note": NOTE, "results": results}


def attach_methods(result, context=None, *, limit=8):
    """Keep the spectrum results useful if the optional reference package is unavailable."""
    try:
        matches = lookup_candidates(result.get("candidates", []), context, limit=limit)
    except (OSError, ValueError, KeyError, TypeError):
        result["method_warning"] = "方法库缺失或校验异常，未关联文献条件。"
        return result
    result.update(method_note=NOTE, method_credit=CREDIT)
    for c, matched in zip(result.get("candidates", []), matches["results"], strict=True):
        c["methods"] = matched
    return result


def search_library(query, platform="all", limit=20):
    """Use label text for browsing only. Keep CAS, label and key together."""
    q = str(query or "").strip().casefold()
    if not 2 <= len(q) <= 160 or platform not in ("all", "LC", "GC"):
        raise ValueError("请输入 2–160 个字符的名称、缩写、CAS、分子式或 InChIKey，并选定平台。")
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("方法检索的显示数量应在 1 至 100 之间。")
    _, groups, _ = _index()
    found = []
    for fields, entries in groups.items():
        values = [v.casefold() for v in fields]
        if not any(q in v for v in values):
            continue
        rows = [r for r in entries if platform == "all" or r["platform"] == platform]
        if rows:
            found.append((q not in values, fields, rows))
    candidates = []
    for _, (key, cas, name, short, formula), rows in sorted(found)[:limit]:
        candidates.append({"inchikey": key, "cas": cas, "name": name, "abbreviation": short,
                           "formula": formula, "methods": _summarize(rows, limit=200)})
    return {"route": "library", "status": "matches" if found else "no_match", "platform": platform,
            "query": query, "candidate_count": len(found), "truncated": len(found) > limit,
            "candidates": candidates, "method_note": NOTE, "method_credit": CREDIT}
