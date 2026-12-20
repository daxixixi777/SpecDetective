"""Input contracts for the high-resolution MS/MS workflow.

Two unlabelled numbers cannot distinguish intensity from a transition setting.
Use declared acquisition metadata and fail closed on contradictory information.
"""
from __future__ import annotations

import re
import sys

from src.utils.chemistry import get_adduct_info, normalize_adduct, precursor_to_neutral_mass
from src.utils.msp_parser import clean_peaks

METHOD_ROUTES = ("lc-mrm", "gc-mrm", "lc-ms1", "gc-ei")
HRMS_ROUTE = "hrms-msms"
MS1_ROUTE = "hrms-ms1"

# Match method labels as tokens. ESI and GC-APCI-QTOF are not EI.
_NON_SPECTRUM = re.compile(
    r"\b(?:D?MRM|SRM|SIM|MS1|MS\s*1|QQQ?|Q1|Q3|EI|GCMS|GCMSMS)\b|"
    r"ELECTRON\s+(?:IMPACT|IONI[ZS]ATION)|REACTION\s+MONITORING|SELECTED\s+ION\s+MONITORING|"
    r"(?:SINGLE|TRIPLE)\s+QUADRUPOLE|多反应监测|选择反应监测|特征离子|离子对|一级质谱",
    re.I,
)


def positive_number(value, label: str) -> float:
    if type(value) not in (float, int) or not 0 < value <= sys.float_info.max:
        raise ValueError(f"{label} 必须是有限正数")
    return float(value)


def require_precursor(mz: float, adduct: str) -> tuple[str, str]:
    positive_number(mz, "母离子 m/z")
    if not isinstance(adduct, str) or not adduct.strip():
        raise ValueError("请明确提供加合物 --adduct，例如 [M-H]- 或 [M+H]+")
    norm = normalize_adduct(adduct.replace("−", "-"))
    _, polarity, _ = get_adduct_info(norm)
    if precursor_to_neutral_mass(mz, norm) <= 0:
        raise ValueError("给定 m/z 和加合物对应的中性质量必须大于零")
    return norm, polarity


def validate_hrms_peak(peak: dict) -> None:
    """Validate the model/baseline input, leaving benchmark records unchanged."""
    if not isinstance(peak, dict) or peak.get("route", HRMS_ROUTE) != HRMS_ROUTE:
        raise ValueError("此入口仅接受 HRMS/MS 实测峰表，请检查 --route")
    for field in ("ms_level", "spectrum_type", "MS Level"):
        if field in peak and str(peak[field]).strip().upper() not in ("2", "MS2", "MS/MS", "MSMS"):
            raise ValueError("仅支持 MS2 级质谱，MS1 请使用独立入口")
    metadata = " ".join(str(peak.get(f, "")) for f in (
        "instrument_type", "instrument", "platform", "ion_source", "acquisition_mode",
        "ion_source_type", "mode", "Ion Source Type", "Acquisition Mode", "Mass Analyzer Type",
    )).replace("_", " ")
    if (_NON_SPECTRUM.search(metadata) or any(k in peak for k in ("transitions", "q1", "q3", "Q1", "Q3"))
            or (re.search(r"\bGC\b", metadata, re.I) and not re.search(r"\bAPCI\b", metadata, re.I))):
        raise ValueError("输入包含监测通道、GC-EI 或其他不兼容采集信息，请选择对应 --route")
    mz = peak.get("precursor_mz")
    _, polarity = require_precursor(mz, peak.get("adduct"))
    if peak.get("ion_mode") != polarity:
        raise ValueError("ion_mode 缺失或与加合物极性不符")
    if "charge" in peak and (type(peak["charge"]) is not int or
                             peak["charge"] != (1 if polarity == "POSITIVE" else -1)):
        raise ValueError("当前 HRMS/MS 仅支持与加合物一致的单电荷")
    rows = peak.get("peaks")
    if not isinstance(rows, (list, tuple)) or not rows:
        raise ValueError("HRMS/MS 需要含 m/z 和强度的碎片峰表")
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ValueError("每行应为碎片 m/z 与强度组成的数值对")
        positive_number(row[0], "碎片 m/z")
        positive_number(row[1], "碎片强度")
    if not any(row[0] < mz for row in rows):
        raise ValueError("没有低于母离子 m/z 的碎片，请检查是否误传了 Q1/Q3 或 MS1 数据")


def parse_peak_lines(lines: list[str], precursor_mz: float) -> list[list[float]]:
    """Read explicit fragment m/z, intensity pairs. Never skip malformed data rows."""
    positive_number(precursor_mz, "母离子 m/z")
    raw = []
    header_seen = False
    for idx, line in enumerate(lines, 1):
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            if _NON_SPECTRUM.search(line):
                raise ValueError(f"第 {idx} 行标示其他采集模式，请检查 --route")
            continue
        parts = re.split(r"\s*[,;]\s*", line) if "," in line or ";" in line else line.split()
        if len(parts) != 2:
            raise ValueError(f"第 {idx} 行应仅含两列碎片 m/z 和强度")
        if not raw and not header_seen and parts[0].lower() in ("mz", "m/z") and parts[1].lower() in (
                "intensity", "relative_intensity", "强度", "相对强度"):
            header_seen = True
            continue
        try:
            mz, intensity = (positive_number(float(v), "峰值") for v in parts)
        except ValueError as exc:
            raise ValueError(f"第 {idx} 行需要有效的 m/z 与强度，Q1/Q3 请用 --transition") from exc
        raw.append((mz, intensity))
    cleaned = clean_peaks(raw, precursor_mz=precursor_mz, min_rel_intensity=0.001, max_peaks=150)
    if not cleaned or not any(m < precursor_mz for m, _ in cleaned):
        raise ValueError("无可用碎片峰，请检查输入类型与母离子 m/z")
    return cleaned
