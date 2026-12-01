"""Portable, read-only recordings of the model-backed presentation runs.

The recorded responses are compressed JSON artifacts, separate from the mutable
SQLite demo world. Playback never calls the model or changes a service state.
"""

from __future__ import annotations

import json
import os
import re
import gzip
from copy import deepcopy
from pathlib import Path
from typing import Any


DEFAULT_ROOT = Path(__file__).parent / "recordings"
FORMAT_VERSION = 3
SHARDED_VERSION = 2
MONOLITH_VERSION = 1
_RUN_ID = re.compile(r"[a-f0-9]{12}\Z")
_NAME = re.compile(r"[a-z][a-z0-9_]*\Z")


def _root(root: str | Path | None) -> Path:
    return Path(root) if root is not None else DEFAULT_ROOT


def _manifest(root: str | Path | None) -> Path:
    return _root(root) / "manifest.json"


def _validate_run(run: Any, stage: str, scenario: str) -> None:
    if not isinstance(run, dict):
        raise ValueError(f"Запись {stage}/{scenario} должна быть объектом")
    if (run.get("stage"), run.get("scenario")) != (stage, scenario):
        raise ValueError(f"Запись не соответствует сценарию {stage}/{scenario}")
    if run.get("provider") != "cloud" or run.get("status") not in {"completed", "awaiting_approval"}:
        raise ValueError(f"Запись {stage}/{scenario} не является завершённым запуском модели")
    if not isinstance(run.get("trace"), list) or not run.get("id"):
        raise ValueError(f"У записи {stage}/{scenario} нет ID или трейса")


def _validate_header(bundle: Any) -> None:
    if not isinstance(bundle, dict) or bundle.get("format_version") not in {MONOLITH_VERSION, SHARDED_VERSION, FORMAT_VERSION}:
        raise ValueError("Неизвестный формат записанных прогонов")
    if not isinstance(bundle.get("recorded_at"), str) or not bundle["recorded_at"]:
        raise ValueError("Не указано время записи")
    if not isinstance(bundle.get("model"), str) or not bundle["model"]:
        raise ValueError("Не указана модель записи")
    pairs = bundle.get("pairs")
    singletons = bundle.get("singletons")
    reports = bundle.get("reports")
    if not isinstance(pairs, dict) or not isinstance(singletons, dict) or not isinstance(reports, dict):
        raise ValueError("Нет разделов pairs, singletons или reports")


def _pair_key(key: str) -> tuple[str, str]:
    if not isinstance(key, str) or key.count("/") != 1:
        raise ValueError("Некорректная пара записанных прогонов")
    stage, scenario = key.split("/", 1)
    if not _NAME.fullmatch(stage) or not _NAME.fullmatch(scenario):
        raise ValueError("Некорректная пара записанных прогонов")
    return stage, scenario


def _shard_path(
    key: str, *, variant: str | None = None, report: bool = False,
    version: int = FORMAT_VERSION,
) -> str:
    suffix = ".json.gz" if version == FORMAT_VERSION else ".json"
    if report:
        if not _NAME.fullmatch(key):
            raise ValueError("Некорректное имя записанного отчёта")
        return f"reports/{key}{suffix}"
    stage, scenario = _pair_key(key)
    tail = f"__{variant}" if variant else ""
    return f"runs/{stage}__{scenario}{tail}{suffix}"


def _validate_full_bundle(bundle: Any) -> None:
    _validate_header(bundle)
    pairs = bundle["pairs"]
    singletons = bundle["singletons"]
    reports = bundle["reports"]
    for key, pair in pairs.items():
        if not isinstance(pair, dict):
            raise ValueError("Некорректная пара записанных прогонов")
        if set(pair) - {"bad", "good"}:
            raise ValueError("Неизвестный вариант записанного прогона")
        stage, scenario = _pair_key(key)
        for variant, name in (("bad", f"{scenario}_bad"), ("good", scenario)):
            if variant in pair:
                _validate_run(pair[variant], stage, name)
    for key, run in singletons.items():
        if key not in {"cycle/kometa", "state/approval_gate"}:
            raise ValueError(f"Неизвестный одиночный сценарий: {key}")
        stage, scenario = key.split("/", 1)
        _validate_run(run, stage, scenario)
    if any(not isinstance(value, dict) for value in reports.values()):
        raise ValueError("Записанный отчёт должен быть объектом")


def _validate_index(index: Any) -> None:
    _validate_header(index)
    if index["format_version"] not in {SHARDED_VERSION, FORMAT_VERSION}:
        raise ValueError("Ожидался индекс записанных прогонов")
    version = index["format_version"]
    for key, pair in index["pairs"].items():
        _pair_key(key)
        if not isinstance(pair, dict) or set(pair) - {"bad", "good"}:
            raise ValueError("Некорректная пара в индексе")
        for variant, ref in pair.items():
            if ref != _shard_path(key, variant=variant, version=version):
                raise ValueError("Некорректный путь к записанному прогону")
    for key, ref in index["singletons"].items():
        if key not in {"cycle/kometa", "state/approval_gate"} or ref != _shard_path(key, version=version):
            raise ValueError("Некорректный путь к одиночному прогону")
    for key, ref in index["reports"].items():
        if ref != _shard_path(key, report=True, version=version):
            raise ValueError("Некорректный путь к отчёту")


def _read_json(path: Path, label: str) -> Any:
    if path.is_symlink():
        raise ValueError(f"Ссылка вместо {label} запрещена")
    try:
        content = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
        return json.loads(content.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError, EOFError) as error:
        raise ValueError(f"Не удалось прочитать {label}") from error


def _load_manifest(root: str | Path | None) -> dict[str, Any]:
    path = _manifest(root)
    if not path.exists():
        raise KeyError("Записанные прогоны ещё не подготовлены")
    bundle = _read_json(path, "индекс записанных прогонов")
    _validate_header(bundle)
    if bundle["format_version"] == MONOLITH_VERSION:
        _validate_full_bundle(bundle)
    else:
        _validate_index(bundle)
    return bundle


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _write_gzip_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    raw = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    temporary.write_bytes(gzip.compress(raw, compresslevel=9, mtime=0))
    os.replace(temporary, path)


def load_bundle(root: str | Path | None = None) -> dict[str, Any]:
    """Materialize all runs from either the old monolith or the sharded index."""
    bundle = _load_manifest(root)
    if bundle["format_version"] == MONOLITH_VERSION:
        return bundle
    directory = _root(root)
    full = {
        "format_version": FORMAT_VERSION,
        "recorded_at": bundle["recorded_at"],
        "model": bundle["model"],
        "pairs": {
            key: {variant: _read_json(directory / ref, "записанный прогон")
                  for variant, ref in pair.items()}
            for key, pair in bundle["pairs"].items()
        },
        "singletons": {
            key: _read_json(directory / ref, "записанный прогон")
            for key, ref in bundle["singletons"].items()
        },
        "reports": {
            key: _read_json(directory / ref, "записанный отчёт")
            for key, ref in bundle["reports"].items()
        },
    }
    _validate_full_bundle(full)
    return full


def save_bundle(bundle: dict[str, Any], root: str | Path | None = None) -> Path:
    """Atomically replace a v1 monolith during incremental capture."""
    _validate_full_bundle(bundle)
    if bundle["format_version"] != MONOLITH_VERSION:
        raise ValueError("Для v2 используйте split_bundle")
    target = _manifest(root)
    _write_json(target, bundle)
    return target


def split_bundle(root: str | Path | None = None) -> dict[str, Any]:
    """Atomically migrate a v1 or v2 bundle into compressed shards.

    Every shard is written first. The original manifest is replaced only once
    all run and report files exist and the new index has been validated.
    """
    source = _load_manifest(root)
    if source["format_version"] == FORMAT_VERSION:
        return recording_catalog(root)
    bundle = load_bundle(root) if source["format_version"] == SHARDED_VERSION else source
    directory = _root(root)
    index: dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "recorded_at": bundle["recorded_at"],
        "model": bundle["model"],
        "pairs": {}, "singletons": {}, "reports": {},
    }
    for key, pair in bundle["pairs"].items():
        index_pair = index["pairs"].setdefault(key, {})
        for variant, run in pair.items():
            ref = _shard_path(key, variant=variant)
            _write_gzip_json(directory / ref, run)
            index_pair[variant] = ref
    for key, run in bundle["singletons"].items():
        ref = _shard_path(key)
        _write_gzip_json(directory / ref, run)
        index["singletons"][key] = ref
    for key, report in bundle["reports"].items():
        ref = _shard_path(key, report=True)
        _write_gzip_json(directory / ref, report)
        index["reports"][key] = ref
    _validate_index(index)
    _write_json(_manifest(root), index)
    return recording_catalog(root)


def recording_catalog(root: str | Path | None = None) -> dict[str, Any]:
    """Return only availability and provenance, without transferring traces."""
    try:
        bundle = _load_manifest(root)
    except KeyError:
        return {"available": False, "pairs": {}, "singletons": {}, "reports": {}}
    directory = _root(root)

    def present(value: Any) -> bool:
        if bundle["format_version"] == MONOLITH_VERSION:
            return True
        path = directory / value
        return path.is_file() and not path.is_symlink()

    return {
        "available": True,
        "format_version": bundle["format_version"],
        "recorded_at": bundle["recorded_at"],
        "model": bundle["model"],
        "pairs": {key: {"bad": "bad" in pair and present(pair.get("bad")),
                        "good": "good" in pair and present(pair.get("good"))}
                  for key, pair in bundle["pairs"].items()},
        "singletons": {key: present(value) for key, value in bundle["singletons"].items()},
        "reports": {key: present(value) for key, value in bundle["reports"].items()},
    }


def get_recorded_run(
    stage: str, scenario: str, variant: str | None = None,
    root: str | Path | None = None,
) -> dict[str, Any]:
    """Fetch one saved run, marked clearly as a replay of a real API run."""
    bundle = _load_manifest(root)
    if variant in {"bad", "good"}:
        pair = bundle["pairs"].get(f"{stage}/{scenario}")
        if pair is None:
            raise KeyError(f"Нет записи сценария {stage}/{scenario}")
        value = pair.get(variant)
        if value is None:
            raise KeyError(f"Нет записи {variant} для {stage}/{scenario}")
        expected_scenario = f"{scenario}_bad" if variant == "bad" else scenario
    elif variant is None:
        key = f"{stage}/{scenario}"
        value = bundle["singletons"].get(key)
        if value is None:
            raise KeyError(f"Нет записи сценария {stage}/{scenario}")
        expected_scenario = scenario
    else:
        raise ValueError("Вариант записи должен быть bad или good")
    run = (_read_json(_root(root) / value, "записанный прогон")
           if bundle["format_version"] != MONOLITH_VERSION else value)
    _validate_run(run, stage, expected_scenario)
    result = deepcopy(run)
    result["replay"] = {
        "recorded": True,
        "recorded_at": bundle["recorded_at"],
        "model": bundle["model"],
        "source": "saved_openai_api_run",
    }
    return result


def get_recorded_report(name: str, root: str | Path | None = None) -> dict[str, Any]:
    """Fetch an eval or state comparison report captured in the same session."""
    bundle = _load_manifest(root)
    value = bundle["reports"].get(name)
    if value is None:
        raise KeyError(f"Нет записанного отчёта: {name}")
    report = (_read_json(_root(root) / value, "записанный отчёт")
              if bundle["format_version"] != MONOLITH_VERSION else value)
    if not isinstance(report, dict):
        raise ValueError("Записанный отчёт должен быть объектом")
    result = deepcopy(report)
    result["replay"] = {
        "recorded": True,
        "recorded_at": bundle["recorded_at"],
        "model": bundle["model"],
        "source": "saved_openai_api_run",
    }
    return result


def recorded_file_bytes(run_id: str, root: str | Path | None = None) -> bytes:
    """Return a captured synthetic file response by validated run ID."""
    if not _RUN_ID.fullmatch(run_id):
        raise ValueError("Некорректный ID записанного запуска")
    path = _root(root) / "files" / f"{run_id}.txt"
    if path.is_symlink():
        raise ValueError("Ссылка вместо записанного файла запрещена")
    try:
        return path.read_bytes()
    except FileNotFoundError as error:
        raise KeyError(f"Нет записанного файла для запуска: {run_id}") from error
