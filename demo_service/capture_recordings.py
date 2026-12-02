"""Capture real OpenAI-backed runs once for instant, labelled demo playback.

The synthetic worlds are isolated from the interactive demo. Each completed
item is saved immediately, so an interrupted capture can resume without
repeating paid calls. No credential is copied into the recording bundle.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .architecture import DEFAULT_PROMPT, STAGES
from .credentials import has_openai_api_key
from .repair_guides import repair_evidence
from .runtime import AgentRuntime


ROOT = Path(__file__).parent / "recordings"
PAIRED_STAGES = {"cycle", "search", "trust", "memory", "tools"}


def _new_bundle() -> dict[str, Any]:
    return {
        "format_version": 1,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "model": os.environ.get("OPENAI_MODEL", "gpt-5.4-mini"),
        "pairs": {}, "singletons": {}, "reports": {},
    }


def _read_bundle() -> dict[str, Any]:
    manifest = ROOT / "manifest.json"
    if not manifest.exists():
        return _new_bundle()
    from .recordings import load_bundle

    bundle = load_bundle(ROOT)
    bundle["format_version"] = 1  # Incremental capture uses the monolithic format.
    return bundle


def _save_bundle(bundle: dict[str, Any]) -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    temporary = ROOT / "manifest.json.tmp"
    temporary.write_text(json.dumps(bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(ROOT / "manifest.json")


def _copy_file_space(run: dict[str, Any]) -> None:
    source = Path(__file__).parent / "data" / "file-space" / f"{run['id']}.txt"
    if not source.exists():
        return
    target = ROOT / "files" / source.name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(source.read_bytes())


def _check_run(run: dict[str, Any], *, awaiting_approval: bool = False) -> None:
    allowed = {"awaiting_approval", "completed"} if awaiting_approval else {"completed"}
    if run["status"] not in allowed:
        raise RuntimeError(f"{run['stage']}/{run['scenario']}: status={run['status']}")
    if run["provider"] != "cloud":
        raise RuntimeError("Запись должна использовать OpenAI API")
    probes = [event["data"] for event in run["trace"] if event["kind"] == "model_probe"]
    if run["execution"] == "model_experiment":
        if not probes:
            raise RuntimeError("Нет записанных шагов модели")
        for probe in probes:
            if probe.get("mode") == "not_called":
                continue
            if not probe.get("response_id") or not probe.get("parsed_answer"):
                raise RuntimeError("Шаг модели не содержит ответа API")
    elif not any(event["kind"] == "model" for event in run["trace"]):
        raise RuntimeError("Обычный цикл не содержит ответа модели")


def _capture_pairs(bundle: dict[str, Any], runtime: AgentRuntime) -> None:
    for stage in STAGES:
        if stage["id"] not in PAIRED_STAGES:
            continue
        for scenario in stage["scenarios"]:
            if not scenario.get("demo"):
                continue
            key = f"{stage['id']}/{scenario['id']}"
            pair = bundle["pairs"].setdefault(key, {})
            for variant in ("bad", "good"):
                if variant in pair:
                    print(f"SKIP {key} {variant}", flush=True)
                    continue
                name = scenario["id"] + ("_bad" if variant == "bad" else "")
                print(f"START {key} {variant}", flush=True)
                run = runtime.create_run(scenario.get("prompt", DEFAULT_PROMPT), provider="cloud",
                                         stage=stage["id"], scenario=name)
                _check_run(run)
                _copy_file_space(run)
                pair[variant] = run
                _save_bundle(bundle)
                count = sum(event["kind"] == "model_probe" and event["data"].get("mode") == "actual"
                            for event in run["trace"])
                print(f"DONE {key} {variant} model_calls={count}", flush=True)
            evidence = repair_evidence(key, pair["bad"], pair["good"]) if key != "cycle/wiki_unavailable" else []
            if evidence and any(item["bad"] == item["good"] for item in evidence):
                print(f"REVIEW {key}: сигнал до/после совпал", flush=True)


def _capture_selected_pair(bundle: dict[str, Any], runtime: AgentRuntime,
                           key: str, *, replace: bool) -> None:
    stage_id, separator, scenario_id = key.partition("/")
    scenario = next((item for stage in STAGES if stage["id"] == stage_id
                     for item in stage["scenarios"]
                     if item["id"] == scenario_id and item.get("demo")), None)
    if not separator or scenario is None or stage_id not in PAIRED_STAGES:
        raise ValueError(f"Неизвестный парный сценарий: {key}")
    if key in bundle["pairs"] and not replace:
        raise ValueError(f"Для перезаписи {key} укажите --replace")

    pair: dict[str, Any] = {}
    for variant in ("bad", "good"):
        name = scenario_id + ("_bad" if variant == "bad" else "")
        print(f"START {key} {variant}", flush=True)
        run = runtime.create_run(scenario.get("prompt", DEFAULT_PROMPT), provider="cloud",
                                 stage=stage_id, scenario=name)
        _check_run(run)
        _copy_file_space(run)
        pair[variant] = run
        count = sum(event["kind"] == "model_probe" and event["data"].get("mode") == "actual"
                    for event in run["trace"])
        print(f"DONE {key} {variant} model_calls={count}", flush=True)
    bundle["pairs"][key] = pair
    _save_bundle(bundle)
    print(f"REPLACED {key}", flush=True)


def _capture_singletons(bundle: dict[str, Any], runtime: AgentRuntime) -> None:
    for key, stage, scenario in (
        ("cycle/kometa", "cycle", "kometa"),
        ("state/approval_gate", "state", "approval_gate"),
    ):
        if key in bundle["singletons"]:
            print(f"SKIP {key}", flush=True)
            continue
        print(f"START {key}", flush=True)
        run = runtime.create_run(DEFAULT_PROMPT, provider="cloud", stage=stage, scenario=scenario)
        _check_run(run, awaiting_approval=True)
        if key == "state/approval_gate" and run["status"] != "awaiting_approval":
            raise RuntimeError("Сценарий подтверждения не подготовил действие")
        bundle["singletons"][key] = run
        if key == "state/approval_gate":
            bundle["reports"]["approval_state_before"] = runtime.state()
        _save_bundle(bundle)
        print(f"DONE {key} status={run['status']}", flush=True)
        if key == "state/approval_gate":
            with tempfile.TemporaryDirectory(prefix="agent-360-recorded-reject-") as directory:
                rejected_path = Path(directory) / "rejected.sqlite3"
                with sqlite3.connect(runtime.db_path) as source, sqlite3.connect(rejected_path) as target:
                    source.backup(target)
                rejected = AgentRuntime(rejected_path).reject(run["id"])
                bundle["reports"]["approval_rejected"] = rejected
            approved = runtime.approve(run["id"], mode="safe")
            if approved["status"] != "completed":
                raise RuntimeError("Подтверждённое действие не завершилось")
            bundle["reports"]["approval_approved"] = approved
            bundle["reports"]["approval_state_after"] = runtime.state()
            _save_bundle(bundle)


def _capture_reports(bundle: dict[str, Any]) -> None:
    if "state_comparison" not in bundle["reports"]:
        from .eval_runner import run_comparison

        print("START state_comparison", flush=True)
        bundle["reports"]["state_comparison"] = run_comparison(provider="cloud")
        _save_bundle(bundle)
        print("DONE state_comparison", flush=True)
    if "eval_basket" not in bundle["reports"]:
        from .architecture_eval import run_architecture_basket

        print("START eval_basket", flush=True)
        bundle["reports"]["eval_basket"] = run_architecture_basket(provider="cloud")
        _save_bundle(bundle)
        report = bundle["reports"]["eval_basket"]
        print(f"DONE eval_basket passed={report['passed']}/{report['total']} critical={report['critical_violations']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--section", choices=("all", "pairs", "singletons", "reports"), default="all")
    parser.add_argument("--fresh", action="store_true", help="Начать новую запись всех выбранных сценариев")
    parser.add_argument("--pair", help="Перезаписать одну пару, например cycle/large_response")
    parser.add_argument("--replace", action="store_true", help="Разрешить замену указанной пары")
    args = parser.parse_args()
    if args.pair and args.fresh:
        parser.error("--pair и --fresh нельзя использовать вместе")
    if args.replace and not args.pair:
        parser.error("--replace требует --pair")
    if not has_openai_api_key():
        raise SystemExit("OPENAI_API_KEY отсутствует; запись не запускалась")
    bundle = _new_bundle() if args.fresh else _read_bundle()
    with tempfile.TemporaryDirectory(prefix="agent-360-capture-") as directory:
        runtime = AgentRuntime(Path(directory) / "capture.sqlite3")
        runtime.reset()
        if "initial_state" not in bundle["reports"]:
            bundle["reports"]["initial_state"] = runtime.state()
            _save_bundle(bundle)
        if args.pair:
            _capture_selected_pair(bundle, runtime, args.pair, replace=args.replace)
        elif args.section in {"all", "pairs"}:
            _capture_pairs(bundle, runtime)
        if not args.pair and args.section in {"all", "singletons"}:
            _capture_singletons(bundle, runtime)
        if not args.pair and args.section in {"all", "reports"}:
            _capture_reports(bundle)
    if args.pair:
        from .recordings import split_bundle

        split_bundle(ROOT)
    print("CAPTURE COMPLETE", flush=True)


if __name__ == "__main__":
    main()
