"""Local contest workflow. Only an explicitly enabled and confirmed review uses an LLM."""
from __future__ import annotations

import base64
import json
import math
import re
import time
from functools import lru_cache

from src.config import PROJECT_ROOT
from src.tools import method_library
from src.tools.method_screen import screen_methods
from src.tools.offline_screen import screen_exact_mass, screen_hrms
from src.tools.pubchemlite_db import PubChemLiteDB
from src.utils.chemistry import ADDUCT_TABLE, detect_spectral_cues
from src.utils.routing import HRMS_ROUTE, METHOD_ROUTES, MS1_ROUTE, parse_peak_lines, require_precursor, validate_hrms_peak

DEMO_ID = "IN_001_MSBNK-Athens_Univ-AU594951"
DEFAULT_INPUT = {"route": HRMS_ROUTE, "mz": 462.9632, "adduct": "[M-H]-",
                 "instrument": "LC-ESI-QTOF", "energy": "20 eV",
                 "text": "168.9888 1000\n196.983 176.18\n218.9867 854.85\n268.9832 232.23\n418.9737 676.68"}
EXAMPLES = {
    HRMS_ROUTE: DEFAULT_INPUT,
    MS1_ROUTE: {"route": MS1_ROUTE, "mz": 462.9632, "adduct": "[M-H]-"},
    "lc-mrm": {"route": "lc-mrm", "polarity": "negative", "source": "ESI", "text": "463 219\n463 419"},
    "gc-mrm": {"route": "gc-mrm", "source": "EI", "text": "149 65"},
    "lc-ms1": {"route": "lc-ms1", "polarity": "negative", "source": "ESI", "text": "195 196.9 198.9"},
    "gc-ei": {"route": "gc-ei", "source": "EI", "text": "167 305 333 334"},
    "library": {"route": "library", "query": "PFNA", "platform": "all"},
}


@lru_cache(maxsize=1)
def _db():
    return PubChemLiteDB()


@lru_cache(maxsize=1)
def _searcher():
    from src.tools.spectral_tool import SpectralAnalogSearcher
    return SpectralAnalogSearcher()


def _text(value, limit=100):
    if not isinstance(value, str) or len(value) > limit:
        raise ValueError(f"输入须为文本，最长 {limit} 个字符。")
    return value.strip()


def _num(value):
    if type(value) not in (str, int, float) or not str(value).strip():
        raise ValueError("请填写数值。")
    try:
        parsed = float(value)
        if not math.isfinite(parsed):
            raise ValueError()
        return parsed
    except (ValueError, OverflowError):
        raise ValueError("数值格式无效，请使用小数点。") from None


def _channels(text, paired):
    rows = []
    for i, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if not s:
            continue
        tokens = re.split(r"\s*[,;\t，]\s*|\s+", s)
        if not rows and paired and [x.lower() for x in tokens] == ["q1", "q3"]:
            continue
        if paired and len(tokens) != 2:
            raise ValueError(f"第 {i} 行须包含一对 Q1 与 Q3。")
        if paired:
            rows.append([_num(x) for x in tokens])
        else:
            rows.extend(_num(x) for x in tokens)
    if not 1 <= len(rows) <= 64:
        raise ValueError("请提供 1 至 64 个同一对象的通道。")
    return rows


def peak_from_input(data):
    mz = _num(data.get("mz"))
    adduct, polarity = require_precursor(mz, data.get("adduct"))
    lines = _text(data.get("text"), 120000).splitlines()
    peak = dict(peak_id="CUSTOM", split="custom", route=HRMS_ROUTE, precursor_mz=mz,
                ion_mode=polarity, adduct=adduct, instrument_type=_text(data.get("instrument", "")) or "HRMS",
                collision_energy=_text(data.get("energy", "")) or "N/A", peaks=parse_peak_lines(lines, mz))
    validate_hrms_peak(peak)
    return peak


def _is_example(peak):
    return peak == peak_from_input(DEFAULT_INPUT)


def brief_agent(record):
    """Return only final claims, tool names and public usage counts. Never expose request history."""
    p = record["prediction"]
    tel = record["telemetry"]
    return {"model": tel["model"], "level": p["schymanski_level"], "formula": p["predicted_formula"],
            "candidates": [{k: c.get(k) for k in ("rank", "identifier", "name", "formula", "rationale")}
                           for c in p["top5_candidates"]],
            "audit": p.get("evidence_audit", {}), "evidence": p.get("evidence_chain", []),
            "tools": [t["tool"] for t in record["tool_trace"]], "tokens": tel["total_tokens"],
            "seconds": tel["elapsed_sec"], "calls": tel["api_calls"]}


def _replay(peak):
    if not _is_example(peak):
        return None
    path = PROJECT_ROOT / "review_20261218" / "A1_max_v2.json"
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        if (record["peak_id"] != DEMO_ID or record["status"] != "completed" or record["mode"] != "A1"
                or record["precursor_mz"] != peak["precursor_mz"] or record["adduct"] != peak["adduct"]):
            return None
        return {**brief_agent(record), "kind": "historical", "file": path.name, "accession": DEMO_ID[7:]}
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _agent_review(peak):
    from src.agent.llm_client import DualAPIClient
    from src.agent.spec_detective import run_spec_detective
    client = DualAPIClient()
    record = run_spec_detective(peak, client, _db(), _searcher())
    if record["status"] != "completed":
        raise RuntimeError("模型未完成提交。已保留本地结果，请检查网络、服务配置和调用额度。")
    return {**brief_agent(record), "kind": "live"}


@lru_cache(maxsize=96)
def _drawing(smiles):
    """Local RDKit depiction of the registered database structure."""
    if not smiles:
        return None
    from rdkit import Chem, rdBase
    from rdkit.Chem.Draw import rdMolDraw2D
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        drawer = rdMolDraw2D.MolDraw2DCairo(690, 226)
        opts = drawer.drawOptions()
        opts.bondLineWidth = 2.3
        opts.padding = .05
        opts.maxFontSize = 27
        opts.updateAtomPalette({6: (.07, .18, .25), 9: (.03, .45, .39), 8: (.84, .24, .12)})
        drawer.DrawMolecule(mol)
        drawer.FinishDrawing()
        return "data:image/png;base64," + base64.b64encode(drawer.GetDrawingText()).decode("ascii")


def _decorate(result):
    for c in result.get("candidates", [])[:20]:
        # Never assert a database CID for a partial-key match.
        row = None
        if c.get("inchikey"):
            try:
                row = _db().get_by_first_block(c["inchikey"])
            except (OSError, RuntimeError):
                pass
        if row and row["InChIKey"] == c["inchikey"]:
            c["exposure"] = _db().format_knowledge_record(row)
        smiles = c.get("smiles") or (c.get("exposure") or {}).get("smiles")
        try:
            c["structure_png"] = _drawing(smiles)
        except Exception:
            c["structure_png"] = None


def _supplement(peak):
    from src.tools.formula_tool import infer_molecular_formulas
    args = {k: peak[k] for k in ("precursor_mz", "adduct", "peaks")}
    result = {}
    try:
        formula = infer_molecular_formulas(**args, pubchemlite_db=_db(), top_k=10)
        if "error" in formula["engine_status"]:
            raise RuntimeError()
        result["formula"] = formula
    except Exception:
        result["formula_warning"] = "分子式引擎不可用，请检查本地 msbuddy 数据。"
    try:
        result["analogs"] = _searcher().search_analogs(**args, top_k=5)
    except Exception:
        result["analog_warning"] = "参考谱检索不可用，请检查 MassBank 索引和 matchms。"
    return result


def config(online=False):
    out = {"examples": EXAMPLES, "adducts": list(ADDUCT_TABLE), "online": online}
    if online:
        from src.config import load_api_config
        try:
            cfg = load_api_config()
            out.update(provider=cfg.provider, model=cfg.model,
                       online=bool(cfg.api_key and not cfg.api_key.startswith("REPLACE_")))
        except ValueError:
            out["online"] = False
        if not out["online"]:
            out["online_warning"] = "模型设置不完整，仅提供本地分析。"
    try:
        out["library"] = method_library.stats()
    except (OSError, ValueError, KeyError, TypeError):
        out["library"] = None
    return out


def analyze(data, allow_online=False):
    if not isinstance(data, dict):
        raise ValueError("需要一组分析参数。")
    route = _text(data.get("route", ""))
    action = data.get("action", "local")
    if action not in ("local", "supplement", "online") or (action != "local" and route != HRMS_ROUTE):
        raise ValueError("此模式只支持本地查询。")
    if action == "online" and (not allow_online or data.get("confirm") is not True):
        raise ValueError("未开启或未确认在线分析。")
    started = time.monotonic()
    if route == HRMS_ROUTE:
        peak = peak_from_input(data)
        if action == "online":
            return {"agent": _agent_review(peak)}
        if action == "supplement":
            return _supplement(peak)
        result = method_library.attach_methods(screen_hrms(peak, _db()), peak, limit=200)
        result.update(cues=detect_spectral_cues(peak["precursor_mz"], peak["adduct"], peak["peaks"]),
                      instrument=peak["instrument_type"], energy=peak["collision_energy"],
                      peaks=peak["peaks"], replay=_replay(peak))
        if _is_example(peak):
            result["example_accession"] = DEMO_ID[7:]
    elif route == MS1_ROUTE:
        mz = _num(data.get("mz"))
        adduct, pol = require_precursor(mz, data.get("adduct"))
        result = method_library.attach_methods(screen_exact_mass(mz, adduct, _db()),
                                               {"adduct": adduct, "ion_mode": pol}, limit=200)
    elif route == "library":
        result = method_library.search_library(_text(data.get("query"), 160), data.get("platform", "all"))
    elif route in METHOD_ROUTES:
        paired = route.endswith("mrm")
        rows = _channels(_text(data.get("text"), 5000), paired)
        result = screen_methods(route, transitions=rows if paired else None, ions=None if paired else rows,
                                polarity=data.get("polarity"), ion_source=data.get("source"),
                                adduct=data.get("adduct") or None, tolerance_da=_num(data.get("tolerance", 0)))
    else:
        raise ValueError("未知的分析模式。")
    _decorate(result)
    result["elapsed_sec"] = round(time.monotonic() - started, 3)
    return result
