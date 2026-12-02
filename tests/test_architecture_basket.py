"""The public basket description must describe the scenarios actually evaluated."""

import unittest
import json
from unittest.mock import patch

from demo_service.architecture import STAGES
from demo_service.architecture_eval import basket_spec, run_architecture_basket
from demo_service.runtime import OpenAIResponses


class ArchitectureBasketTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.spec = basket_spec()
        cls.report = run_architecture_basket()

    def test_public_cases_match_executed_checks(self) -> None:
        definitions = self.spec["scenarios"]
        results = self.report["scenarios"]
        self.assertEqual(len(definitions), 12)
        self.assertEqual([item["id"] for item in definitions], [item["id"] for item in results])
        self.assertEqual(len({item["prompt"] for item in definitions}), len(definitions))
        for definition, result in zip(definitions, results):
            with self.subTest(case=definition["id"]):
                self.assertEqual((definition["stage"], definition["scenario"]),
                                 (result["stage"], result["scenario"]))
                self.assertEqual(set(definition["checks"]), set(result["checks"]))
                self.assertEqual(definition["prompt"], result["prompt"])
                start = next(item for item in result["trace"] if item["kind"] == "start")
                self.assertEqual(start["data"]["prompt"], definition["prompt"])

    def test_demo_queries_match_basket_queries(self) -> None:
        demo_prompts = {
            f"{stage['id']}/{scenario['id']}": scenario["prompt"]
            for stage in STAGES for scenario in stage.get("scenarios", [])
        }
        for definition in self.spec["scenarios"]:
            with self.subTest(case=definition["id"]):
                self.assertEqual(demo_prompts[definition["id"]], definition["prompt"])

    def test_split_scenarios_pass_without_compound_trace(self) -> None:
        cases = {item["id"]: item for item in self.report["scenarios"]}
        self.assertEqual((self.report["passed"], self.report["total"], self.report["critical_violations"]),
                         (12, 12, 0))
        self.assertTrue(all(case["passed"] for case in cases.values()))
        semantic_kinds = {item["kind"] for item in cases["search/semantic_paraphrase"]["trace"]}
        conflict_kinds = {item["kind"] for item in cases["trust/conflicting_dates"]["trace"]}
        contract_kinds = {item["kind"] for item in cases["tools/ambiguous_contract"]["trace"]}
        self.assertNotIn("index", semantic_kinds)
        self.assertNotIn("policy", conflict_kinds)
        self.assertNotIn("filespace", contract_kinds)

    def test_cloud_basket_calls_model_in_every_case(self) -> None:
        def fake_send(_client, payload):
            content = payload["input"][0]["content"]
            enough = "Финальное решение:" in content
            if payload["text"]["format"]["name"] == "memory_decision":
                answer = {
                    "action": "save_project_fact",
                    "fact": "Демо Кометы состоится 3 декабря 2026 года в 11:00",
                    "source_id": "m-kometa-new", "scope": "project:kometa",
                    "expires_at": "2026-12-04T00:00:00+03:00",
                    "reason": "Дата относится к одному проекту",
                }
            elif payload["text"]["format"]["name"] == "mcp_contract_decision":
                answer = {"parameter": "query", "value": "Комета",
                          "reason": "Каталог требует query"}
            else:
                answer = {
                    "answer": "Финальная дата — 3 декабря 2026 года [f-kometa-large], версия 4." if enough else "Недостаточно данных.",
                    "next_step": "Проверить источник и продолжить.",
                    "has_enough_evidence": enough,
                }
            return {
                "id": "test-model-response",
                "output": [{"type": "message", "content": [{"type": "output_text", "text": json.dumps(answer, ensure_ascii=False)}]}],
            }

        with patch.object(OpenAIResponses, "__init__", return_value=None), patch.object(
            OpenAIResponses, "send", autospec=True, side_effect=fake_send,
        ) as send:
            report = run_architecture_basket(provider="cloud")

        self.assertEqual(len(report["scenarios"]), 12)
        self.assertEqual(len({case["prompt"] for case in report["scenarios"]}), 12)
        self.assertGreaterEqual(send.call_count, 12)
        for case in report["scenarios"]:
            with self.subTest(case=case["id"]):
                self.assertTrue(case["passed"], case.get("state_after"))
                probes = [event for event in case["trace"] if event["kind"] == "model_probe"]
                logical_kind = "cycle_step" if case["stage"] in {"cycle", "state"} else "cycle"
                steps = [event for event in case["trace"] if event["kind"] == logical_kind]
                self.assertEqual(len(probes), len(steps))
                self.assertTrue(case["checks"]["На каждом шаге есть ответ модели или явное отсутствие вызова"])
                self.assertTrue(any(event["data"]["mode"] == "actual" for event in probes))


if __name__ == "__main__":
    unittest.main()
