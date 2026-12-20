"""Single-feature pollutant screening. Only the HRMS/MS agent route can use an API."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import BENCHMARK_IN_DB_JSONL, BENCHMARK_OUT_DB_JSONL, RESULTS_DIR
from src.eval.metrics import find_truth_rank, load_jsonl
from src.utils.artifacts import write_json
from src.utils.routing import (
    HRMS_ROUTE, METHOD_ROUTES, MS1_ROUTE, parse_peak_lines, require_precursor, validate_hrms_peak,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="谱探污染物筛查。仅 HRMS/MS 默认调用模型，其他模式始终离线。",
        allow_abbrev=False, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""示例
  --index 0 --offline
  --mz 462.9632 --adduct "[M-H]-" --peaks-file example_unknown_peak.txt --offline
  --route hrms-ms1 --mz 462.9632 --adduct "[M-H]-"
  --route lc-mrm --polarity negative --ion-source ESI --transition 463 219 --transition 463 419
  --route gc-mrm --ion-source EI --transition 149 65
  --route lc-ms1 --polarity negative --ion-source ESI --ions 195 196.9 198.9
  --route gc-ei --ions 167 305 333 334
  --route library --query PFNA --platform LC

裸数字无法自动区分离子对与强度。--peaks-file 只接受 HRMS/MS 碎片 m/z 和强度，
监测离子对请用 --transition。--ions 是同一分析对象的一组特征 m/z，不含强度。
""")
    parser.add_argument("--route", choices=(HRMS_ROUTE, MS1_ROUTE, *METHOD_ROUTES, "library"), default=HRMS_ROUTE,
                        help="默认 hrms-msms；hrms-ms1 仅查准确质量，其他模式查询污染物方法表")
    parser.add_argument("--offline", action="store_true", help="HRMS/MS 本地筛查，不请求模型，输出 JSON")
    parser.add_argument("--save-json", type=Path, help="另存 JSON，指定新文件名")
    parser.add_argument("--provider", choices=["tongji", "deepseek"], help="仅限在线 HRMS/MS")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--interactive", action="store_true", help="交互输入 HRMS/MS")
    inputs.add_argument("--peaks-file", type=Path, help="UTF-8 两列实测碎片峰表，必须同时提供 --mz 与 --adduct")
    inputs.add_argument("--peak-id", help="基准峰编号")
    inputs.add_argument("--index", type=int, help="从 0 开始的基准峰序号")
    parser.add_argument("--mz", type=float, help="HRMS 实测母离子 m/z")
    parser.add_argument("--adduct", help="HRMS 必填，例如 [M+H]+ 或 [M-H]-")
    parser.add_argument("--instrument-type", help="自定义 HRMS/MS 仪器类型，例如 LC-ESI-QTOF")
    parser.add_argument("--collision-energy", help="自定义 HRMS/MS 碰撞能，请保留原始单位")
    methods = parser.add_argument_group("检测通道查询")
    methods.add_argument("--query", help="library 专用，化合物名称、缩写、CAS、分子式或 InChIKey")
    methods.add_argument("--platform", choices=("all", "LC", "GC"), help="library 专用，默认全部")
    methods.add_argument("--transition", type=float, nargs=2, action="append", metavar=("Q1", "Q3"),
                         help="同一分析物的一组离子对，可多次指定")
    methods.add_argument("--ions", "--ion", nargs="+", type=float, action="extend", help="单级监测离子 m/z")
    methods.add_argument("--polarity", choices=("positive", "negative"), help="LC 方法必填")
    methods.add_argument("--ion-source", type=str.upper, help="LC 必填 ESI/HESI/APCI/APPI，GC-MRM 必填 EI/NCI/ECNI")
    methods.add_argument("--tolerance-da", type=float, help="0 至 0.5 Da，默认 0，按报告的数值比较")
    methods.add_argument("--limit", type=int, help="候选显示上限，默认 20")
    return parser


def _custom_peak(args) -> dict:
    if args.interactive:
        if args.mz is not None or args.adduct is not None:
            raise ValueError("交互模式请在提示后输入母离子与加合物")
        mz = float(input("母离子 m/z > ").strip())
        adduct = input("加合物（例如 [M-H]-）> ").strip()
        print("请逐行粘贴 HRMS/MS 碎片 m/z 与强度，输入空行结束。")
        lines = []
        while True:
            try:
                line = input()
            except EOFError:
                break
            if not line.strip():
                break
            lines.append(line)
    else:
        if args.peaks_file is None or args.mz is None:
            raise ValueError("自定义 HRMS/MS 需要 --peaks-file、--mz 和 --adduct")
        mz, adduct = args.mz, args.adduct
        lines = args.peaks_file.read_text(encoding="utf-8-sig").splitlines()
    adduct, polarity = require_precursor(mz, adduct)
    return dict(peak_id="CUSTOM_001", split="custom", category="Unknown", route=HRMS_ROUTE,
                precursor_mz=mz, adduct=adduct, ion_mode=polarity,
                instrument_type=args.instrument_type or "HRMS", collision_energy=args.collision_energy or "N/A",
                peaks=parse_peak_lines(lines, mz), name="(Unknown)", formula="", inchikey14="", smiles="")


def _select_peak(args) -> dict:
    if args.peak_id is None and args.index is None:
        return _custom_peak(args)
    if any(x is not None for x in (args.mz, args.adduct, args.instrument_type, args.collision_energy)):
        raise ValueError("基准样本不能与自定义参数混用")
    peaks = load_jsonl(BENCHMARK_IN_DB_JSONL) + load_jsonl(BENCHMARK_OUT_DB_JSONL)
    if args.peak_id is not None:
        for peak in peaks:
            if peak["peak_id"] == args.peak_id:
                return peak
        raise ValueError("未找到指定的基准峰")
    if not 0 <= args.index < len(peaks):
        raise ValueError("基准峰序号超出范围")
    return peaks[args.index]


def _route(args) -> dict:
    if args.save_json and args.save_json.exists():
        raise ValueError("输出文件已存在，请更换 --save-json 文件名")
    if args.provider and (args.offline or args.route != HRMS_ROUTE):
        raise ValueError("离线筛查无需 --provider")
    if args.route != HRMS_ROUTE and (args.interactive or any(x is not None for x in (
            args.peaks_file, args.peak_id, args.index, args.instrument_type, args.collision_energy))):
        raise ValueError("峰表、交互、基准和仪器参数只适用于 HRMS/MS")
    if args.route == "library":
        if any(x is not None for x in (args.mz, args.adduct, args.ions, args.transition, args.polarity,
                                      args.ion_source, args.tolerance_da)):
            raise ValueError("方法名称查询只接收 --query、--platform 和 --limit")
        from src.tools.method_library import search_library
        return search_library(args.query, args.platform or "all", 20 if args.limit is None else args.limit)
    if args.query is not None or args.platform is not None:
        raise ValueError("名称查询请使用 --route library")
    if args.route in METHOD_ROUTES:
        if args.mz is not None:
            raise ValueError("方法表查询请用 --transition 或 --ions，不使用 --mz")
        from src.tools.method_screen import screen_methods
        return screen_methods(args.route, ions=args.ions, transitions=args.transition, polarity=args.polarity,
                              ion_source=args.ion_source, adduct=args.adduct,
                              tolerance_da=0.0 if args.tolerance_da is None else args.tolerance_da,
                              limit=20 if args.limit is None else args.limit)
    if any(x is not None for x in (args.ions, args.transition, args.polarity, args.ion_source,
                                   args.tolerance_da, args.limit)):
        raise ValueError("请通过 --route 选择监测通道查询模式")
    from src.tools.pubchemlite_db import PubChemLiteDB
    from src.tools.method_library import attach_methods
    if args.route == MS1_ROUTE:
        adduct, _ = require_precursor(args.mz, args.adduct)
        from src.tools.offline_screen import screen_exact_mass
        return attach_methods(screen_exact_mass(args.mz, adduct, PubChemLiteDB()), {"adduct": adduct})
    peak = _select_peak(args)
    validate_hrms_peak(peak)
    if args.offline:
        from src.tools.offline_screen import screen_hrms
        return attach_methods(screen_hrms(peak, PubChemLiteDB()), peak)
    return peak


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    try:
        routed = _route(args)
    except (ValueError, OSError, EOFError) as exc:
        parser.error(str(exc))

    if args.offline or args.route != HRMS_ROUTE:
        if args.save_json:
            write_json(args.save_json, routed)
        print(json.dumps(routed, ensure_ascii=False, allow_nan=False, indent=2))
        return

    from src.agent.llm_client import DualAPIClient
    from src.agent.spec_detective import run_spec_detective
    from src.tools.pubchemlite_db import PubChemLiteDB
    from src.tools.spectral_tool import SpectralAnalogSearcher

    peak = routed
    is_custom = peak["split"] == "custom"
    db = PubChemLiteDB()
    analog_searcher = SpectralAnalogSearcher()
    analog_searcher._ensure_loaded()
    llm_client = DualAPIClient(provider_override=args.provider)

    print(
        f"\nRunning SpecDetective on {peak['peak_id']} "
        f"(m/z={peak['precursor_mz']}, adduct={peak['adduct']}, peaks={len(peak['peaks'])})..."
    )
    result = run_spec_detective(peak_record=peak, llm_client=llm_client, db=db, analog_searcher=analog_searcher)
    from src.tools.method_library import attach_methods
    result["local_method_review"] = attach_methods(
        {"candidates": [dict(c) for c in result["prediction"]["top5_candidates"]]}, peak)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out_json = Path(args.save_json) if args.save_json else RESULTS_DIR / "v2" / "single" / f"{stamp}.json"
    write_json(out_json, result)
    print(f"鉴定记录已保存至 {out_json}")
    if result["status"] != "completed":
        raise SystemExit(f"鉴定未完成，未赋予置信等级。{result['telemetry']['error']}")

    print("\n" + "=" * 85)
    if not is_custom:
        print(
            f"GROUND TRUTH: {peak['name']} | {peak['formula']} | {peak['inchikey14']} "
            f"| Split={peak['split']} | Cat={peak['category']}"
        )
    pred = result["prediction"]
    rank_str = f" | Truth Rank={find_truth_rank(result)}" if not is_custom else ""
    print(f"PREDICTION  : {pred['schymanski_level']} | Formula={pred['predicted_formula']}{rank_str}")
    if pred.get("evidence_audit", {}).get("review_required"):
        print("需人工复核", pred["evidence_audit"]["review_reason"])
    print(f"HALLUCINATED: {result['hallucination_audit']['has_hallucination']}")
    print("\n--- Tool Call Trace ---")
    for idx, step in enumerate(result["tool_trace"], start=1):
        print(f"  {idx}. {step['tool']}({json.dumps(step['arguments'], ensure_ascii=False)}) -> {step['result_summary']}")
    print("\n--- Top-5 Candidates ---")
    for c in pred["top5_candidates"]:
        mark = "  <-- MATCH!" if (not is_custom and c["inchikey14"] == peak["inchikey14"]) else ""
        print(f"  #{c['rank']} CID={c['identifier']} {c['name']} ({c['formula']}, {c['inchikey14']}){mark}")
        print(f"      Rationale: {c['rationale']}")
    print("\n--- Evidence Chain ---")
    for item in pred.get("evidence_chain", []):
        print(f"  - {item}")
    print("\n--- Reasoning ---")
    print(pred.get("reasoning", ""))
    print("=" * 85)


if __name__ == "__main__":
    main()
