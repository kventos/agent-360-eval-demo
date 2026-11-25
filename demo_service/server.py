"""Local HTTP UI and API for the live agent demonstration."""

from __future__ import annotations

import argparse
import json
import os
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .credentials import has_openai_api_key
from .runtime import AgentRuntime


DEFAULT_PROMPT = (
    "Найди последнее согласование по проекту «Комета» и план демо. "
    "Коротко расскажи, о чём договорились, со ссылками на источники. "
    "Подготовь встречу, но создай её только после моего подтверждения."
)
INDEX = Path(__file__).with_name("static") / "index.html"


def make_handler(runtime: AgentRuntime) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "Agent360Demo/0.1"

        def _json(self, status: int, payload: Any) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _body(self) -> dict[str, Any]:
            size = int(self.headers.get("Content-Length", "0"))
            if size > 1_000_000:
                raise ValueError("Слишком большой запрос")
            raw = self.rfile.read(size) if size else b"{}"
            value = json.loads(raw)
            if not isinstance(value, dict):
                raise ValueError("Ожидается JSON-объект")
            return value

        def _handle_error(self, error: Exception) -> None:
            if isinstance(error, (ValueError, json.JSONDecodeError)):
                status = 400
            elif isinstance(error, KeyError):
                status = 404
            else:
                status = 500
                traceback.print_exc()
            self._json(status, {"error": str(error)})

        def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
            path = urlparse(self.path).path
            try:
                if path == "/":
                    raw = INDEX.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(raw)
                elif path == "/api/config":
                    self._json(200, {
                        "cloud_available": has_openai_api_key(),
                        "model": os.environ.get("OPENAI_MODEL", "gpt-5.4-mini"),
                        "sample_prompt": DEFAULT_PROMPT,
                    })
                elif path == "/api/state":
                    self._json(200, runtime.state())
                elif path.startswith("/api/runs/"):
                    self._json(200, runtime.get_run(path.split("/")[3]))
                elif path == "/health":
                    self._json(200, {"ok": True})
                else:
                    self._json(404, {"error": "Маршрут не найден"})
            except Exception as error:
                self._handle_error(error)

        def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
            path = urlparse(self.path).path
            try:
                body = self._body()
                if path == "/api/reset":
                    runtime.reset()
                    self._json(200, {"ok": True, "state": runtime.state()})
                elif path == "/api/runs":
                    self._json(200, runtime.create_run(
                        str(body.get("prompt", "")), str(body.get("provider", "scripted")),
                        background=True,
                    ))
                elif path.startswith("/api/runs/") and path.endswith("/resume"):
                    self._json(200, runtime.resume_run(path.split("/")[3], background=True))
                elif path.startswith("/api/runs/") and path.endswith("/approve"):
                    run_id = path.split("/")[3]
                    self._json(200, runtime.approve(
                        run_id, str(body.get("mode", "safe")), bool(body.get("fault", False))
                    ))
                elif path.startswith("/api/runs/") and path.endswith("/reject"):
                    self._json(200, runtime.reject(path.split("/")[3]))
                elif path == "/api/eval":
                    from .eval_runner import run_evaluation

                    self._json(200, run_evaluation(
                        provider=str(body.get("provider", "scripted")),
                        mode=str(body.get("mode", "safe")),
                    ))
                elif path == "/api/eval/compare":
                    from .eval_runner import run_comparison

                    self._json(200, run_comparison(
                        provider=str(body.get("provider", "scripted")),
                    ))
                else:
                    self._json(404, {"error": "Маршрут не найден"})
            except Exception as error:
                self._handle_error(error)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--db", type=Path, default=Path(__file__).parent / "data" / "demo.sqlite3")
    args = parser.parse_args()
    runtime = AgentRuntime(args.db)
    if not runtime.world.search_mail(""):
        runtime.reset()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(runtime))
    server.daemon_threads = True
    print(f"Agent demo: http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
