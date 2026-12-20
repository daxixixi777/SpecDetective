"""Launch the local competition workbench on a loopback-only ephemeral port."""
from __future__ import annotations

import argparse
import json
import secrets
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.contest import EXAMPLES, analyze, config

ASSETS = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
          "/app.css": ("app.css", "text/css")}


class LocalServer(ThreadingHTTPServer):
    def __init__(self, port=0, allow_online=False):
        super().__init__(("127.0.0.1", port), Handler)
        self.host = f"127.0.0.1:{self.server_port}"
        self.url = "http://" + self.host
        self.token = secrets.token_urlsafe(32)
        self.allow_online = allow_online
        self.slot = threading.BoundedSemaphore(1)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _reply(self, status, body, mime="application/json"):
        content = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; "
                         "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'")
        self.end_headers()
        try:
            self.wfile.write(content)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def _allowed(self):
        return (self.headers.get("Host") == self.server.host
                and self.headers.get("Origin", self.server.url) == self.server.url
                and self.headers.get("Sec-Fetch-Site") in (None, "same-origin", "none"))

    def do_GET(self):
        if not self._allowed():
            return self._reply(403, {"error": "仅允许本机使用。"})
        if self.path in ASSETS:
            name, mime = ASSETS[self.path]
            data = (ROOT / "web" / name).read_bytes()
            if name == "index.html":
                data = data.replace(b"__SESSION__", self.server.token.encode())
            return self._reply(200, data, mime)
        if self.path == "/api/config":
            return self._reply(200, config(self.server.allow_online))
        self._reply(404, {"error": "未找到页面。"})

    def do_POST(self):
        if self.path != "/api/analyze":
            return self._reply(404, {"error": "未找到接口。"})
        if (not self._allowed() or self.headers.get("X-Session") != self.server.token
                or self.headers.get_content_type() != "application/json"):
            return self._reply(403, {"error": "请从本机启动窗口重新打开页面。"})
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 512000:
                raise ValueError("请求内容过长或为空。")
            data = json.loads(self.rfile.read(size))
        except (ValueError, UnicodeError, RecursionError):
            return self._reply(400, {"error": "输入为空、格式无效或超过 500 KB。"})
        if not self.server.slot.acquire(blocking=False):
            return self._reply(409, {"error": "已有分析正在运行，请稍后再试。"})
        try:
            result = analyze(data, self.server.allow_online)
            self._reply(200, result)
        except ValueError as exc:
            # Never return provider exceptions or request contents to clients.
            message = ("请检查本地模型设置及输入。" if isinstance(data, dict) and data.get("action") == "online"
                       else str(exc)[:180])
            self._reply(400, {"error": message})
        except Exception as exc:
            print("分析异常", type(exc).__name__, flush=True)
            online = isinstance(data, dict) and data.get("action") == "online"
            self._reply(500, {"error": ("在线分析未完成，请检查模型设置和网络。本地结果仍可用。" if online
                                        else "本地分析未完成，请检查输入、数据库和 Java 环境，或运行自检。")})
        finally:
            self.server.slot.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--enable-ai", action="store_true", help="允许用户在页面逐次确认调用付费接口")
    parser.add_argument("--check", action="store_true", help="本地运行七种示例和分子式、类似物检查后退出")
    args = parser.parse_args()
    if args.check:
        library = config()["library"]
        print(library)
        if library is None:
            raise RuntimeError("方法库校验未通过")
        expected = {"hrms-msms": 5, "hrms-ms1": 5, "lc-mrm": 1, "gc-mrm": 7,
                    "lc-ms1": 5, "gc-ei": 1, "library": 1}
        for route, example in EXAMPLES.items():
            result = analyze(example)
            if len(result.get("candidates", [])) != expected[route] or result.get("method_warning"):
                raise RuntimeError(f"{route} 示例无有效结果")
            if route == "hrms-msms" and (not result["replay"] or not result["candidates"][0]["methods"]["records"]):
                raise RuntimeError("公开示例缺少历史回放或方法证据")
            print(route, len(result["candidates"]), "OK", flush=True)
        full = analyze({**EXAMPLES["hrms-msms"], "action": "supplement"})
        if not (full.get("formula", {}).get("msbuddy_top_formulas") and full.get("analogs", {}).get("analogs")):
            raise RuntimeError("请检查本地分子式和参考谱引擎。")
        print("msbuddy + matchms OK")
        return
    with LocalServer(args.port, args.enable_ai) as server:
        print("谱探 SpecDetective    " + server.url, flush=True)
        print("请保持窗口开启。按 Ctrl+C 退出。" + ("  可手动确认在线解读。" if args.enable_ai else "  仅本地分析。"))
        if not args.no_browser:
            webbrowser.open(server.url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
