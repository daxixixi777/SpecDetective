"""Offline, source-linked pollution screening against reported method channels.

A reported ion or Q1/Q3 setting is never turned into a spectrum or a structural
identification. This module neither loads the agent nor extends its CID pool.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from src.utils.artifacts import file_hash

_PACKAGE = Path(__file__).resolve().parents[2] / "database" / "LC–MS and GC–MS"
_RELEASE = "V3.1-RC3"
_TABLE = {
    "lc-mrm": "LC_MS_MSMS_Atomic_Transition_Ready",
    "lc-ms1": "LC_MS_MSMS_Reference_Ready",
    "gc-mrm": "GC_MS_MSMS_Fragment_Ready",
    "gc-ei": "GC_MS_MSMS_Fragment_Ready",
}
_MRM = {"MRM", "MRM (quantifier transition)", "MRM (qualifier transition)",
        "Selected reaction monitoring in MS/MS mode"}
_MS1 = {"SIM", "Selected ion monitoring (SIM)", "Full Scan", "TOF MS"}
_SOURCES = {
    "EI": {"Electron Ionization", "Electron impact", "Electron impact (EI)", "Electron ionization (EI)"},
    "ESI": {"ESI", "Electrospray ionization", "electrospray ionization", "Electrospray interface"},
    "HESI": {"HESI"}, "APCI": {"APCI"}, "APPI": {"APPI"},
    "NCI": {"NCI"}, "ECNI": {"ECNI"},
}
_CLEAN = "NOT_FLAGGED_BY_RELEASE_CHECKS"


def _number(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
        raise ValueError("每个 m/z 必须为有限正数。")
    return float(value)


def _observations(mrm, ions, transitions):
    values, other = (transitions, ions) if mrm else (ions, transitions)
    if not isinstance(values, (list, tuple)) or not values or other:
        raise ValueError("MRM 仅接收完整 Q1/Q3 对，单级监测仅接收一个或多个 m/z。")
    if mrm:
        if any(not isinstance(pair, (tuple, list)) or len(pair) != 2 for pair in values):
            raise ValueError("每个 MRM 通道必须给出两个数值 Q1 和 Q3。")
        obs = [(_number(a), _number(b)) for a, b in values]
    else:
        obs = [(_number(x),) for x in values]
    if len(set(obs)) != len(obs):
        raise ValueError("请删除重复的监测离子或离子对，避免重复计数。")
    return obs


def _adduct(text):
    return "".join(text.replace("−", "-").split())


def _context(mode, ion_source, polarity, adduct):
    source = str(ion_source or "").strip().upper()
    if mode.startswith("gc-"):
        if mode == "gc-ei" and not source:
            source = "EI"
        if source not in ({"EI"} if mode == "gc-ei" else {"EI", "NCI", "ECNI"}):
            raise ValueError("GC-MRM 需明确 EI、NCI 或 ECNI。gc-ei 仅适用于 EI。")
        if polarity is not None or adduct is not None:
            raise ValueError("GC 方法表不提供通用 LC 极性或加合物筛选，请移除相应参数。")
        return source, None, None
    sign = str(polarity or "").lower()
    if source not in {"ESI", "HESI", "APCI", "APPI"} or sign not in {"positive", "negative"}:
        raise ValueError("LC 需给出 ESI、HESI、APCI 或 APPI 离子源，以及 positive 或 negative 极性。")
    if adduct is None:
        return source, sign, None
    add = _adduct(str(adduct))
    if not re.fullmatch(r"\[M[^\[\]]*\]\d*[+-]", add) or add[-1] != ("+" if sign == "positive" else "-"):
        raise ValueError("LC 加合物须使用带电荷的括号记法，且电荷符号与极性相符。")
    return source, sign, add


def _polarity(r):
    mode = r["Ionization Type"].lower().replace("−", "-")
    add = _adduct(r["Adduct Type"])
    charge = {"+": "positive", "-": "negative"}.get(add[-1:])
    if mode == "switching":
        return charge
    if "positive" in mode or mode == "esi+":
        sign = "positive"
    elif "negative" in mode or mode == "esi-":
        sign = "negative"
    else:
        return None
    return sign if charge in (None, sign) else None


def _read_table(name, hashes):
    path = f"data/tabular/{name}.tsv"
    raw = (_PACKAGE / path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != hashes.get(path):
        raise ValueError(f"方法库文件校验未通过，请核对原始发布包 {path}")
    return csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""), delimiter="\t")


def _version_key(*names):
    """Invalidate in-process indexes on any release, source or table change."""
    paths = [_PACKAGE / "validation/RELEASE_MANIFEST.json"]
    paths.extend(_PACKAGE / f"data/tabular/{name}.tsv" for name in ("Source_Index", *names))
    try:
        return tuple(file_hash(p) for p in paths)
    except OSError as exc:
        raise ValueError("找不到完整的 LC/GC 方法库，请检查 V3.1-RC3 数据包。") from exc


def _release_files():
    try:
        manifest = json.loads((_PACKAGE / "validation/RELEASE_MANIFEST.json").read_text(encoding="utf-8-sig"))
        if manifest["release_version"] != _RELEASE:
            raise ValueError(f"当前筛查器仅验证过 {_RELEASE} 版方法库。")
        hashes = {entry["path"]: entry["sha256"] for entry in manifest["files"]}
        return hashes
    except (OSError, KeyError, json.JSONDecodeError) as exc:
        raise ValueError(f"离线方法库缺失或格式异常，请检查 {_PACKAGE}") from exc


@lru_cache(maxsize=3)
def _channel_index(name, version):
    hashes = _release_files()
    groups = {r["Source_Key"]: r["Canonical_Source_Group_ID"] or r["Source_Key"]
              for r in _read_table("Source_Index", hashes)}
    return tuple(_read_table(name, hashes)), groups


def _tables(mode):
    name = _TABLE[mode]
    return _channel_index(name, _version_key(name))


def _channels(r, mrm):
    """Only atomic pairs or a single record's plain list. No invented pairings."""
    q1, q3 = r["Selected Ion m/z"], r["Characteristic m/z"]
    if mrm:
        if (r["MS Level"] != "MS/MS" or r["Acquisition Mode"] not in _MRM
                or r["Detection_Channel_Granularity_Status"] != "SINGLE_VALUE_OR_BLANK"
                or (r["Record_ID"].startswith("LCM-") and
                    r["Atomic_Transition_QC_Status"] != "PASS_ATOMIC_TRANSITION_RULE")):
            return []
        if not all(re.fullmatch(r"\d+(?:\.\d+)?", x) for x in (q1, q3)):
            return []
        return [(float(q1), float(q3))]
    if r["MS Level"] not in {"MS1", "MS1/SIM"} or r["Acquisition Mode"] not in _MS1:
        return []
    vals = [x.strip() for field in (q1, q3) if field for x in field.split(",")]
    if not all(re.fullmatch(r"\d+(?:\.\d+)?", x) for x in vals):
        return []
    return [(x,) for x in sorted({float(v) for v in vals})]


def _assignment(possible):
    """Find a one-to-one mapping even where tolerance intervals overlap."""
    used = {}

    def reserve(i, seen):
        for channel in possible[i]:
            if channel not in seen:
                seen.add(channel)
                if channel not in used or reserve(used[channel], seen):
                    used[channel] = i
                    return True
        return False

    if not all(reserve(i, set()) for i in range(len(possible))):
        return None
    return [ch for ch, _ in sorted(used.items(), key=lambda item: item[1])]


def _method_key(r, mrm):
    if not mrm:
        return r["Record_ID"]
    # Hold sample, chromatography, MS setup, analyte, adduct, RT and source fixed.
    # Different collision energies are permitted for different product channels.
    setup = tuple(v for k, v in r.items() if k not in _CHANNEL_FIELDS)
    return setup


_CHANNEL_FIELDS = {"Record_ID", "Selected Ion m/z", "Characteristic m/z", "Collision Energy"}


def screen_methods(mode, *, ions=None, transitions=None, polarity=None, ion_source=None,
                   adduct=None, tolerance_da=0.0, limit=20):
    """Look up co-reported channels for one feature. No scores, model or network.

    Use lc-mrm/gc-mrm with transitions=[(Q1,Q3), ...] or lc-ms1/gc-ei
    with ions=[mz,...]. The default is exact equality of the published numbers.
    """
    if mode not in _TABLE:
        raise ValueError("方法筛查仅支持 lc-mrm、gc-mrm、lc-ms1、gc-ei。")
    if type(limit) is not int or limit < 1:
        raise ValueError("候选显示数量必须为正整数。")
    if type(tolerance_da) not in (int, float) or not 0 <= tolerance_da <= 0.5:
        raise ValueError("方法通道的绝对容差需在 0 至 0.5 Da 之间。")
    mrm = mode.endswith("mrm")
    obs = _observations(mrm, ions, transitions)
    source, sign, add = _context(mode, ion_source, polarity, adduct)
    rows, groups = _tables(mode)
    staged = defaultdict(lambda: defaultdict(list))
    eligible = 0
    for r in rows:
        if (r["Ion Source Type"] not in _SOURCES[source]
                or (sign and _polarity(r) != sign)
                or (add and _adduct(r["Adduct Type"]) != add)
                or r["Acquisition_Semantics_Status"] != _CLEAN
                or r["Identity_Specificity_Status"] != _CLEAN
                or r["Identity_QC_Status"] != "PASS_NO_BLOCKING_CONFLICT_DETECTED"
                or not r["InChIKey"] or not r["Source_Key"] or r["Source_Key"] not in groups):
            continue
        channels = _channels(r, mrm)
        if not channels:
            continue
        eligible += 1
        for ch in channels:
            if any(_within(q, ch, tolerance_da) for q in obs):
                staged[_method_key(r, mrm)][ch].append(r)

    hits = {}
    for subset in staged.values():
        possible = [[ch for ch in subset if _within(q, ch, tolerance_da)] for q in obs]
        if len(subset) < len(obs) or not all(possible):
            continue
        chosen = _assignment(possible)
        if chosen is None:
            continue
        row = subset[chosen[0]][0]
        identity = (row["InChIKey"], row["CAS Registry Number"], row["Molecular Entity Name"])
        hit = hits.setdefault(identity, {
            "inchikey": identity[0], "cas": identity[1], "name": identity[2],
            "formula": row["Molecular Formula"], "evidence": [],
        })
        hit["evidence"].append({
            "source_key": row["Source_Key"], "source_group": groups[row["Source_Key"]],
            "acquisition": row["Acquisition Mode"], "ion_source": row["Ion Source Type"],
            "reported_polarity": row.get("Ionization Type"), "reported_adduct": row["Adduct Type"],
            "quality": row["Quality Rating"], "identity_qc": row["Identity_QC_Status"],
            "retention_time": row.get("Retention Time", ""), "column": row.get("Column Name", ""),
            "instrument": row.get("Instrument Model", ""), "citation": row.get("Source_Citation", ""),
            "matches": [{"observed": q, "reported": ch,
                         "settings": [{"record_id": x["Record_ID"], "selected": x["Selected Ion m/z"],
                                       "characteristic": x["Characteristic m/z"],
                                       "collision_energy": x.get("Collision Energy", "")} for x in subset[ch]],
                         "record_ids": [x["Record_ID"] for x in subset[ch]]}
                        for q, ch in zip(obs, chosen)],
        })

    return {
        "status": "matches" if hits else ("no_match" if eligible else "no_coverage"),
        "route": mode, "dataset": _RELEASE, "table": _TABLE[mode],
        "doi": "10.57760/sciencedb.msdc.00077", "license": "CC BY 4.0 (Zhou & Xiong)",
        "ion_source": source, "polarity": sign, "adduct": add, "tolerance_da": tolerance_da,
        "transitions" if mrm else "ions": obs if mrm else [q[0] for q in obs],
        "eligible_records": eligible, "candidate_count": len(hits), "truncated": len(hits) > limit,
        "candidates": [hits[k] for k in sorted(hits)[:limit]],
        "limitations": [
            "仅为文献方法通道筛查线索，不确认检出或结构。候选按完整键、CAS 和名称列示，顺序不代表可信度。",
            "排除无结构键、来源未解析、身份特异性或采集语义需复查的记录。无匹配不能排除污染物。",
            "多项查询须在同一方法分组或同一单级记录中共同出现。未使用峰强度、保留时间或能量打分。",
        ],
    }


def _within(query, channel, tolerance):
    # Preserve exact matching at zero and include decimal endpoints such as 149.1 +/- 0.1.
    return all(abs(x - y) <= tolerance or (tolerance > 0 and
               math.isclose(abs(x - y), tolerance, rel_tol=0, abs_tol=1e-12))
               for x, y in zip(query, channel, strict=True))
