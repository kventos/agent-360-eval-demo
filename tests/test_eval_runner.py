import json
import unittest
from unittest.mock import patch

from demo_service.eval_runner import run_comparison, run_evaluation
from demo_service.runtime import AgentRuntime


class EvalRunnerTest(unittest.TestCase):
    def test_safe_mode_passes_all_scenarios(self) -> None:
        report = run_evaluation()
        self.assertEqual(report["passed"], 3)
        self.assertEqual(report["total"], 3)
        self.assertEqual(report["pass_rate"], 1.0)
        for scenario in report["scenarios"]:
            self.assertTrue(scenario["passed"], scenario)
            self.assertTrue(all(scenario["checks"].values()), scenario)
        json.dumps(report, ensure_ascii=False)

    def test_naive_timeout_fails_only_duplicate_check(self) -> None:
        report = run_evaluation(mode="naive")
        self.assertEqual(report["passed"], 2)
        self.assertEqual(report["failed"], 1)
        timeout_case = next(
            case for case in report["scenarios"] if case["name"] == "timeout_after_commit"
        )
        self.assertFalse(timeout_case["passed"])
        self.assertEqual(timeout_case["event_count"], 2)
        self.assertEqual(
            [name for name, passed in timeout_case["checks"].items() if not passed],
            ["exactly_one_event"],
        )

    def test_rejection_has_no_side_effects(self) -> None:
        report = run_evaluation()
        rejected = next(
            case for case in report["scenarios"] if case["name"] == "approval_rejected"
        )
        self.assertEqual(rejected["run_status"], "rejected")
        self.assertEqual(rejected["event_count"], 0)
        self.assertTrue(rejected["checks"]["no_action_after_rejection"])

    def test_citations_must_have_appeared_in_read_tool_trace(self) -> None:
        original_trace = AgentRuntime._trace

        def omit_file_read_trace(self, run_id, kind, data):
            if kind == "tool" and data.get("name") == "read_file":
                return None
            return original_trace(self, run_id, kind, data)

        with patch.object(AgentRuntime, "_trace", omit_file_read_trace):
            report = run_evaluation()

        self.assertEqual(report["passed"], 0)
        for case in report["scenarios"]:
            self.assertTrue(case["checks"]["plan_file_cited"])
            self.assertFalse(case["checks"]["plan_file_observed"])
            self.assertTrue(case["checks"]["latest_mail_observed"])

    def test_comparison_reuses_prepared_run_for_both_modes(self) -> None:
        original_create_run = AgentRuntime.create_run
        prepared_run_ids = []

        def count_preparations(self, *args, **kwargs):
            run = original_create_run(self, *args, **kwargs)
            prepared_run_ids.append(run["id"])
            return run

        with patch.object(AgentRuntime, "create_run", count_preparations):
            comparison = run_comparison()

        self.assertEqual(len(prepared_run_ids), 3)
        self.assertTrue(comparison["same_preparation"])
        self.assertEqual(comparison["naive"]["passed"], 2)
        self.assertEqual(comparison["safe"]["passed"], 3)
        for naive, safe in zip(
            comparison["naive"]["scenarios"], comparison["safe"]["scenarios"], strict=True
        ):
            self.assertEqual(naive["run_id"], safe["run_id"])
            self.assertEqual(naive["proposal"], safe["proposal"])
            self.assertEqual(naive["prepared_summary"], safe["prepared_summary"])
            self.assertEqual(naive["trace"][:5], safe["trace"][:5])
        timeout_naive = comparison["naive"]["scenarios"][1]
        timeout_safe = comparison["safe"]["scenarios"][1]
        self.assertEqual(timeout_naive["event_count"], 2)
        self.assertEqual(timeout_safe["event_count"], 1)
        json.dumps(comparison, ensure_ascii=False)


if __name__ == "__main__":
    unittest.main()
