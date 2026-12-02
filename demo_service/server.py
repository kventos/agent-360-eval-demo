"""Local HTTP UI and API for the live agent demonstration."""

from __future__ import annotations

import argparse
import json
import os
import re
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .architecture import DEFAULT_PROMPT, architecture_catalog
from .credentials import has_openai_api_key
from .runtime import AgentRuntime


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
                elif path == "/api/architecture":
                    self._json(200, architecture_catalog())
                elif path == "/api/repair-guides":
                    from .repair_guides import repair_guides

                    self._json(200, repair_guides())
                elif path == "/api/recordings":
                    from .recordings import recording_catalog

                    self._json(200, recording_catalog())
                elif path.startswith("/api/recordings/report/"):
                    from .recordings import get_recorded_report

                    self._json(200, get_recorded_report(path.rsplit("/", 1)[-1]))
                elif path == "/api/eval/basket":
                    from .architecture_eval import basket_spec

                    self._json(200, basket_spec())
                elif path.startswith("/api/source-files/"):
                    from .file_space import SOURCE_DOWNLOADS

                    run_id = path.rsplit("/", 1)[-1]
                    if not re.fullmatch(r"[a-f0-9]{12}", run_id):
                        raise ValueError("Некорректный ID исходного файла")
                    source = SOURCE_DOWNLOADS / f"{run_id}.txt"
                    if source.is_symlink():
                        raise ValueError("Ссылка вместо исходного файла запрещена")
                    try:
                        raw = source.read_bytes()
                    except FileNotFoundError:
                        from .recordings import recorded_file_bytes

                        raw = recorded_file_bytes(run_id)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.send_header("Content-Disposition", f'attachment; filename="{run_id}.txt"')
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(raw)
                elif path.startswith("/api/filespace/"):
                    from .architecture_lab import FILE_SPACE

                    run_id = path.rsplit("/", 1)[-1]
                    if not re.fullmatch(r"[a-f0-9]{12}", run_id):
                        raise ValueError("Некорректный ID запуска")
                    try:
                        raw = (FILE_SPACE / f"{run_id}.txt").read_bytes()
                    except FileNotFoundError:
                        from .recordings import recorded_file_bytes

                        raw = recorded_file_bytes(run_id)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.send_header("Content-Disposition", f'attachment; filename="{run_id}.txt"')
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(raw)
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
                        stage=str(body.get("stage", "cycle")),
                        scenario=body.get("scenario"),
                    ))
                elif path == "/api/recordings/run":
                    from .recordings import get_recorded_run

                    self._json(200, get_recorded_run(
                        str(body.get("stage", "")), str(body.get("scenario", "")),
                        body.get("variant"),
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
                    from .architecture_eval import run_architecture_basket

                    self._json(200, run_architecture_basket(
                        provider=str(body.get("provider", "cloud")),
                    ))
                elif path == "/api/eval/compare":
                    from .eval_runner import run_comparison

                    self._json(200, run_comparison(
                        provider=str(body.get("provider", "scripted")),
                    ))
                elif path == "/api/repair-evidence":
                    from .repair_guides import repair_evidence, repair_guides

                    key = str(body.get("key", ""))
                    if key not in repair_guides():
                        raise ValueError("Неизвестный сценарий исправления")
                    stage, scenario = key.split("/", 1)
                    bad_id, good_id = str(body.get("bad_id", "")), str(body.get("good_id", ""))
                    try:
                        bad = runtime.get_run(bad_id)
                    except KeyError:
                        from .recordings import get_recorded_run

                        bad = get_recorded_run(stage, scenario, "bad")
                    try:
                        good = runtime.get_run(good_id)
                    except KeyError:
                        from .recordings import get_recorded_run

                        good = get_recorded_run(stage, scenario, "good")
                    if bad["id"] != bad_id or good["id"] != good_id:
                        raise ValueError("ID прогонов не совпадают с сохранённой записью")
                    if (bad["stage"], bad["scenario"]) != (stage, f"{scenario}_bad"):
                        raise ValueError("Ошибочный запуск не относится к выбранному сценарию")
                    if (good["stage"], good["scenario"]) != (stage, scenario):
                        raise ValueError("Исправленный запуск не относится к выбранному сценарию")
                    if bad["status"] != "completed" or good["status"] != "completed":
                        raise ValueError("Оба запуска должны завершиться")
                    self._json(200, {"evidence": repair_evidence(key, bad["trace"], good["trace"])})
                else:
                    self._json(404, {"error": "Маршрут не найден"})
            except Exception as error:
                self._handle_error(error)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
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
