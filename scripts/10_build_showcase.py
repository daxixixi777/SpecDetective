"""Bundle the seven fixed, public examples as a read-only, standalone competition demo."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.contest import EXAMPLES, analyze, config
from src.utils.artifacts import atomic_write


def build_page():
    settings = config(online=False)
    if not settings["library"]:
        raise RuntimeError("请先检查 LC/GC 方法库。")
    results = {key: analyze(data) for key, data in EXAMPLES.items()}
    main = results["hrms-msms"]
    main["supplement"] = analyze({**EXAMPLES["hrms-msms"], "action": "supplement"})
    if not (main["replay"] and main["supplement"].get("analogs", {}).get("analogs")
            and main["supplement"].get("formula", {}).get("msbuddy_top_formulas")
            and all(r.get("candidates") for r in results.values())):
        raise RuntimeError("示例未全部通过，请先运行赛前自检。")
    for record in results.values():
        record["presentation"] = "固定案例回放"
    payload = json.dumps({"config": settings, "results": results}, ensure_ascii=False, allow_nan=False,
                         separators=(",", ":")).replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    web = ROOT / "web"
    page = (web / "index.html").read_text(encoding="utf-8")
    js = (web / "app.js").read_text(encoding="utf-8")
    css = (web / "app.css").read_text(encoding="utf-8")
    if "</script" in js.lower() or "</style" in css.lower():
        raise ValueError("Cannot inline unescaped closing tags.")
    page = page.replace('<meta name="session" content="__SESSION__">',
                        """<meta http-equiv="Content-Security-Policy" content="default-src 'none'; """
                        """img-src data:; script-src 'unsafe-inline'; style-src 'unsafe-inline'; """
                        """connect-src 'none'; base-uri 'none'; form-action 'none'">""")
    page = page.replace("<title>谱探 · SpecDetective</title>", "<title>谱探 · 离线案例回放</title>")
    page = page.replace('<link rel="stylesheet" href="/app.css">', "<style>" + css + "</style>")
    page = page.replace('<script type="module" src="/app.js"></script>', "")
    page = page.replace("</body>", '<script type="application/json" id="cases">' + payload +
                        '</script><script type="module">' + js + "</script></body>")
    return page


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"谱探_离线展演.html")
    parser.add_argument("--replace",action="store_true",help="更新已有的本工具生成的展演页")
    args = parser.parse_args()
    path = args.output
    if path.suffix.lower() != ".html" or (path.exists() and
            (not args.replace or 'id="cases"' not in path.read_text(encoding="utf-8"))):
        parser.error("请指定新 HTML 文件，或用 --replace 更新已有的展演页。")
    atomic_write(path, build_page())
    print(f"7 个公开案例已打包至 {path}")
