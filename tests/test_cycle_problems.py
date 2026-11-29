"""Behavioral checks for the three agent-cycle failures shown in the talk."""

import tempfile
import unittest
from pathlib import Path

from demo_service.architecture import DEFAULT_PROMPT
from demo_service.architecture_eval import (
    _catalog_budget_case,
    _large_response_case,
    _no_progress_case,
)
from demo_service.runtime import AgentRuntime


def events(run: dict, kind: str) -> list[dict]:
    return [item["data"] for item in run["trace"] if item["kind"] == kind]


class CycleProblemTest(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory(prefix="agent-cycle-test-")
        self.addCleanup(temporary.cleanup)
        self.runtime = AgentRuntime(Path(temporary.name) / "world.sqlite3")
        self.runtime.reset()

    def run_scenario(self, scenario: str) -> dict:
        run = self.runtime.create_run(
            DEFAULT_PROMPT, provider="scripted", stage="cycle", scenario=scenario
        )
        self.assertEqual(run["status"], "completed", run.get("error"))
        return run

    def test_repeated_result_stops_cycle_and_reports_unverified_wiki(self) -> None:
        run = self.run_scenario("wiki_unavailable")
        checks = events(run, "progress_guard")
        self.assertGreaterEqual(len(checks), 2)
        self.assertTrue(any(
            item.get("same_call") and item.get("same_result") and item.get("new_facts") == 0
            for item in checks
        ))
        self.assertNotEqual(checks[-1]["decision"], "continue")
        self.assertIn("вики", run["summary"].casefold())
        self.assertEqual(self.runtime.state()["events"], [])
        self.assertTrue(_no_progress_case(self.runtime, run)["passed"])

    def test_catalog_filter_reduces_measured_context_cost(self) -> None:
        run = self.run_scenario("catalog_pressure")
        budgets = {item["variant"]: item for item in events(run, "catalog_budget")}
        before, after = budgets["before"], budgets["after"]
        self.assertGreater(before["estimated_tokens"], after["estimated_tokens"])
        self.assertGreater(after["headroom_tokens"], before["headroom_tokens"])
        self.assertLess(before["headroom_tokens"], 0)
        self.assertGreaterEqual(after["headroom_tokens"], 0)
        self.assertLess(after["count"], before["count"])
        self.assertTrue(_catalog_budget_case(self.runtime, run)["passed"])

    def test_file_space_restores_fact_lost_by_naive_context_cut(self) -> None:
        run = self.run_scenario("large_response")
        assembly = {item["variant"]: item for item in events(run, "context_assembly")}
        self.assertFalse(assembly["before"]["fact_present"])
        self.assertTrue(assembly["after"]["fact_present"])
        self.assertTrue(assembly["after"]["citation_present"])
        self.assertFalse(assembly["after"]["full_file_in_context"])
        self.assertTrue(_large_response_case(self.runtime, run)["passed"])


if __name__ == "__main__":
    unittest.main()
