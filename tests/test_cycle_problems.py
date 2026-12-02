"""Behavioral checks for the three agent-cycle failures shown in the talk."""

import json
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from demo_service.architecture import DEFAULT_PROMPT
from demo_service.architecture_eval import (
    _catalog_budget_case,
    _large_response_case,
    _no_progress_case,
)
from demo_service.runtime import AgentRuntime
from demo_service.cycle_problems import run_cycle_problem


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

    def run_direct(self, scenario: str) -> dict:
        with tempfile.TemporaryDirectory(prefix="cycle-variant-") as directory:
            trace = []
            with patch("demo_service.cycle_problems.FILE_SPACE", Path(directory) / "filespace"), patch(
                "demo_service.cycle_problems.SOURCE_DOWNLOADS", Path(directory) / "source-downloads"
            ):
                summary = run_cycle_problem(
                    scenario, uuid.uuid4().hex[:12],
                    lambda kind, data: trace.append({"kind": kind, "data": data}),
                )
            return {"trace": trace, "summary": summary}

    def test_repeated_result_stops_cycle_and_reports_unverified_wiki(self) -> None:
        run = self.run_scenario("wiki_unavailable")
        steps = events(run, "cycle_step")
        self.assertEqual(len(steps), 4)
        self.assertTrue(all(step["variant"] == "after" for step in steps))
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

    def test_without_guard_retries_same_error_until_global_step_limit(self) -> None:
        bad = self.run_scenario("wiki_unavailable_bad")
        fixed = self.run_scenario("wiki_unavailable")
        bad_steps = events(bad, "cycle_step")
        fixed_steps = events(fixed, "cycle_step")

        self.assertEqual(len(bad_steps), 6)
        self.assertEqual(len(fixed_steps), 4)
        self.assertEqual([step["title"] for step in bad_steps[:3]],
                         [step["title"] for step in fixed_steps[:3]])
        self.assertEqual(len(events(bad, "tool_error")), 4)
        self.assertEqual(len(events(fixed, "tool_error")), 2)
        self.assertFalse(events(bad, "progress_guard"))
        self.assertEqual(bad_steps[-1]["status"], "stalled")
        self.assertEqual(fixed_steps[-1]["status"], "partial")
        self.assertEqual(bad_steps[-1]["progress_check"]["enabled"], False)
        self.assertTrue(fixed_steps[-1]["progress_check"]["same_result"])
        self.assertEqual(fixed_steps[-1]["progress_check"]["decision"], "partial")

    def test_each_variant_exposes_model_input_and_output_for_every_step(self) -> None:
        class FakeModel:
            model = "test-model"

            def send(self, payload: dict) -> dict:
                return {
                    "id": "test-response",
                    "output": [{"type": "message", "content": [{
                        "type": "output_text",
                        "text": json.dumps({
                            "answer": "Проверил наблюдение.",
                            "next_step": "Проверить следующий шаг.",
                            "has_enough_evidence": False,
                        }),
                    }]}],
                }

        with patch("demo_service.runtime.OpenAIResponses", FakeModel):
            bad = self.runtime.create_run(
                DEFAULT_PROMPT, provider="cloud", stage="cycle",
                scenario="wiki_unavailable_bad",
            )
            fixed = self.runtime.create_run(
                DEFAULT_PROMPT, provider="cloud", stage="cycle",
                scenario="wiki_unavailable",
            )

        self.assertEqual(bad["status"], "completed", bad.get("error"))
        self.assertEqual(fixed["status"], "completed", fixed.get("error"))
        for run, expected in ((bad, 6), (fixed, 4)):
            steps = events(run, "cycle_step")
            self.assertEqual(len(steps), expected)
            self.assertEqual(len(events(run, "model_probe")), expected)
            self.assertTrue(all(step["model_exchange"]["mode"] == "actual" for step in steps))
            self.assertTrue(all(step["model_exchange"]["input"] for step in steps))
            self.assertTrue(all(step["model_exchange"]["output"] for step in steps))

        bad_input = events(bad, "model_probe")[-1]["request_payload"]["input"][0]["content"]
        fixed_input = events(fixed, "model_probe")[-1]["request_payload"]["input"][0]["content"]
        self.assertNotIn('"kind": "progress_guard"', bad_input)
        self.assertIn('"kind": "progress_guard"', fixed_input)
        self.assertIn('"decision": "partial"', fixed_input)
        self.assertIn("m-kometa-new", fixed_input)
        self.assertIn("f-kometa-plan", fixed_input)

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

    def test_catalog_has_two_runs_with_own_cycle_steps(self) -> None:
        bad = self.run_direct("catalog_pressure_bad")
        fixed = self.run_direct("catalog_pressure")
        bad_steps = events(bad, "cycle_step")
        fixed_steps = events(fixed, "cycle_step")
        self.assertEqual(len(bad_steps), 3)
        self.assertEqual(len(fixed_steps), 4)
        self.assertTrue(all(step["variant"] == "before" for step in bad_steps))
        self.assertTrue(all(step["variant"] == "after" for step in fixed_steps))
        self.assertEqual([step["title"] for step in bad_steps[:2]],
                         [step["title"] for step in fixed_steps[:2]])
        self.assertFalse(bad_steps[-1]["model_called"])
        self.assertIn("бюджет", bad_steps[-1]["model_block_reason"])
        self.assertEqual({budget["variant"] for budget in events(fixed, "catalog_budget")},
                         {"before", "after"})
        self.assertTrue(all(step["model_context"] for step in bad_steps + fixed_steps))

    def test_file_space_restores_fact_lost_by_naive_context_cut(self) -> None:
        run = self.run_scenario("large_response")
        assembly = {item["variant"]: item for item in events(run, "context_assembly")}
        self.assertFalse(assembly["before"]["fact_present"])
        self.assertTrue(assembly["after"]["fact_present"])
        self.assertTrue(assembly["after"]["citation_present"])
        self.assertFalse(assembly["after"]["full_file_in_context"])
        self.assertTrue(_large_response_case(self.runtime, run)["passed"])

    def test_large_response_has_two_runs_with_own_cycle_steps(self) -> None:
        bad = self.run_direct("large_response_bad")
        fixed = self.run_direct("large_response")
        bad_steps = events(bad, "cycle_step")
        fixed_steps = events(fixed, "cycle_step")
        self.assertEqual(len(bad_steps), 2)
        self.assertEqual(len(fixed_steps), 4)
        self.assertTrue(all(step["variant"] == "before" for step in bad_steps))
        self.assertTrue(all(step["variant"] == "after" for step in fixed_steps))
        self.assertEqual(bad_steps[0]["title"], fixed_steps[0]["title"])
        self.assertEqual(bad_steps[-1]["model_context_mode"], "naive_cut")
        self.assertNotIn("Финальное решение:", bad_steps[-1]["model_context"])
        self.assertEqual(fixed_steps[-1]["model_context_mode"], "targeted_excerpt")
        self.assertIn("Финальное решение:", fixed_steps[-1]["model_context"])
        bad_file = next(item["result"] for item in events(bad, "tool") if item["name"] == "read_file")
        good_file = next(item["result"] for item in events(fixed, "tool") if item["name"] == "read_file")
        self.assertEqual(bad_file["encoding"], "base64")
        self.assertTrue(bad_file["content_base64"])
        self.assertNotIn("download_url", bad_file)
        self.assertIn("/api/source-files/", good_file["download_url"])
        self.assertNotIn("content_base64", good_file)
        self.assertTrue(any(item["name"] == "download_file" for item in events(fixed, "tool")))
        self.assertEqual({item["variant"] for item in events(fixed, "context_assembly")},
                         {"before", "after"})


if __name__ == "__main__":
    unittest.main()
