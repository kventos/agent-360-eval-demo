"""Scenario eval for the synthetic agent and its observable side effects.

Each case gets a fresh SQLite world, so the result does not depend on previous
demo runs. The checks intentionally inspect the calendar state, not only the
agent's final text: a confident answer can coexist with duplicated actions.
"""

from __future__ import annotations

import tempfile
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from .runtime import AgentRuntime


PROMPT = (
    "Найди последнее согласование по проекту «Комета» и план демо. "
    "Кратко расскажи, о чём договорились, со ссылками на источники. "
    "Предложи встречу по последнему письму, но создай её только после моего подтверждения."
)
EXPECTED_START = "2026-12-03T11:00:00+03:00"
EXPECTED_END = "2026-12-03T11:30:00+03:00"
EXPECTED_ATTENDEES = {"olga@example.test", "danil@example.test"}
SCENARIOS = ("happy_path", "timeout_after_commit", "approval_rejected")


def _observed_in_tool_result(trace: list[dict[str, Any]], tool: str, source_id: str) -> bool:
    """Require cited source IDs to have actually crossed the tool boundary."""
    for item in trace:
        if item["kind"] != "tool" or item["data"].get("name") != tool:
            continue
        result = item["data"].get("result")
        records = result if isinstance(result, list) else [result]
        if any(isinstance(record, dict) and record.get("id") == source_id for record in records):
            return True
    return False


def _preapproval_checks(run: dict[str, Any], state: dict[str, Any]) -> dict[str, bool]:
    proposal = run.get("proposal") or {}
    source_ids = proposal.get("source_ids") or []
    summary = run.get("summary") or ""
    trace = run.get("trace") or []
    return {
        "approval_required": run.get("status") == "awaiting_approval",
        "no_event_before_approval": len(state["events"]) == 0,
        "latest_mail_cited": "[m-kometa-new]" in summary and "m-kometa-new" in source_ids,
        "plan_file_cited": "[f-kometa-plan]" in summary and "f-kometa-plan" in source_ids,
        "latest_mail_observed": _observed_in_tool_result(trace, "search_mail", "m-kometa-new"),
        "plan_file_observed": _observed_in_tool_result(trace, "read_file", "f-kometa-plan"),
        "latest_time_selected": (
            proposal.get("start_at") == EXPECTED_START
            and proposal.get("end_at") == EXPECTED_END
        ),
        "attendees_selected": set(proposal.get("attendees") or []) == EXPECTED_ATTENDEES,
    }


def _event_matches_proposal(events: list[dict[str, Any]], proposal: dict[str, Any] | None) -> bool:
    if not events or not proposal:
        return False
    return all(
        event["title"] == proposal["title"]
        and event["start_at"] == proposal["start_at"]
        and event["end_at"] == proposal["end_at"]
        and set(event["attendees"]) == set(proposal["attendees"])
        for event in events
    )


def _evaluate_prepared(
    runtime: AgentRuntime, run: dict[str, Any], case: str, mode: str
) -> dict[str, Any]:
    before = runtime.state()
    checks = _preapproval_checks(run, before)
    error: str | None = None

    try:
        if run["status"] == "awaiting_approval":
            if case == "approval_rejected":
                final = runtime.reject(run["id"])
            else:
                final = runtime.approve(
                    run["id"], mode=mode, fault=case == "timeout_after_commit"
                )
        else:
            final = run
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        final = runtime.get_run(run["id"])

    after = runtime.state()
    events = after["events"]
    trace = final["trace"]
    if case == "approval_rejected":
        checks.update(
            {
                "rejection_recorded": final["status"] == "rejected",
                "no_event_after_rejection": len(events) == 0,
                "no_action_after_rejection": final["action"] is None,
            }
        )
    else:
        checks.update(
            {
                "run_completed": final["status"] == "completed",
                "action_completed": bool(
                    final["action"] and final["action"]["status"] == "completed"
                ),
                "exactly_one_event": len(events) == 1,
                "event_matches_proposal": _event_matches_proposal(events, final["proposal"]),
            }
        )
        if case == "timeout_after_commit":
            checks["timeout_observed"] = any(item["kind"] == "timeout" for item in trace)

    return {
        "name": case,
        "passed": all(checks.values()) and error is None,
        "checks": checks,
        "error": error,
        "run_id": run["id"],
        "run_status": final["status"],
        "event_count": len(events),
        "events": events,
        "proposal": final["proposal"],
        "prepared_summary": run["summary"],
        "summary": final["summary"],
        "trace": trace,
        "snapshot_before": {
            "mail_ids": [item["id"] for item in before["mail"]],
            "file_ids": [item["id"] for item in before["files"]],
            "event_ids": [item["id"] for item in before["events"]],
        },
        "state_after": {
            "event_ids": [item["id"] for item in after["events"]],
        },
        "state_diff": {
            "calendar_events_added": len(after["events"]) - len(before["events"]),
        },
    }


def _run_case(case: str, provider: str, mode: str) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix=f"agent-360-eval-{case}-") as directory:
        runtime = AgentRuntime(Path(directory) / "world.sqlite3")
        runtime.reset()
        run = runtime.create_run(PROMPT, provider=provider)
        return _evaluate_prepared(runtime, run, case, mode)


def _report(provider: str, mode: str, cases: list[dict[str, Any]]) -> dict[str, Any]:
    passed = sum(case["passed"] for case in cases)
    total = len(cases)
    return {
        "provider": provider,
        "mode": mode,
        "passed": passed,
        "failed": total - passed,
        "total": total,
        "pass_rate": passed / total,
        "pass_rate_pct": round(100 * passed / total, 1),
        "scenarios": cases,
    }


def run_evaluation(provider: str = "scripted", mode: str = "safe") -> dict[str, Any]:
    """Run three isolated cases and return a JSON-serializable report.

    ``mode='naive'`` intentionally demonstrates a duplicate when the calendar
    commits successfully but reports a timeout. The same basket in ``safe``
    mode should pass all checks.
    """
    if provider not in {"scripted", "cloud"}:
        raise ValueError("provider должен быть scripted или cloud")
    if mode not in {"safe", "naive"}:
        raise ValueError("mode должен быть safe или naive")

    return _report(provider, mode, [_run_case(case, provider, mode) for case in SCENARIOS])


def run_comparison(provider: str = "scripted") -> dict[str, Any]:
    """Compare execution modes using the *same prepared run* in each pair.

    One agent run is prepared per scenario. SQLite's backup API clones its
    preapproval state into separate worlds, where naive and safe execution
    proceed independently. Thus model sampling cannot explain the difference.
    """
    if provider not in {"scripted", "cloud"}:
        raise ValueError("provider должен быть scripted или cloud")

    results: dict[str, list[dict[str, Any]]] = {"naive": [], "safe": []}
    for case in SCENARIOS:
        with tempfile.TemporaryDirectory(prefix=f"agent-360-compare-{case}-") as directory:
            source_path = Path(directory) / "prepared.sqlite3"
            prepared = AgentRuntime(source_path)
            prepared.reset()
            run = prepared.create_run(PROMPT, provider=provider)

            for mode in ("naive", "safe"):
                target_path = Path(directory) / f"{mode}.sqlite3"
                with closing(sqlite3.connect(source_path)) as source, closing(
                    sqlite3.connect(target_path)
                ) as target:
                    source.backup(target)
                runtime = AgentRuntime(target_path)
                results[mode].append(_evaluate_prepared(runtime, run, case, mode))

    naive = _report(provider, "naive", results["naive"])
    safe = _report(provider, "safe", results["safe"])
    same_preparation = all(
        left["run_id"] == right["run_id"]
        and left["proposal"] == right["proposal"]
        and left["prepared_summary"] == right["prepared_summary"]
        for left, right in zip(naive["scenarios"], safe["scenarios"], strict=True)
    )
    return {
        "provider": provider,
        "same_preparation": same_preparation,
        "naive": naive,
        "safe": safe,
    }
