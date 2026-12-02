"""A recorded memory write must follow, and match, the model's decision."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from demo_service.architecture import SCENARIO_PROMPTS
from demo_service.runtime import AgentRuntime, OpenAIResponses


class MemoryModelFlowTests(unittest.TestCase):
    def test_memory_record_is_caused_by_model_choice(self) -> None:
        decisions = {
            "bad": {
                "action": "save_preference", "fact": "Пользователь всегда выбирает 3 декабря в 11:00",
                "source_id": "m-kometa-new", "scope": "user_global",
                "expires_at": None, "reason": "Просьба запомнить трактуется как привычка",
            },
            "good": {
                "action": "save_project_fact", "fact": "Демо Кометы назначено на 3 декабря в 11:00",
                "source_id": "m-kometa-new", "scope": "project:kometa",
                "expires_at": "2026-12-04T00:00:00+03:00",
                "reason": "Это дата одного события",
            },
        }

        def fake_send(_client, payload):
            if payload["text"]["format"]["name"] == "memory_decision":
                variant = "bad" if "Учебная ошибочная политика" in payload["instructions"] else "good"
                answer = decisions[variant]
            else:
                answer = {
                    "answer": "Найдено письмо о дате демо.",
                    "next_step": "Выбрать тип памяти.",
                    "has_enough_evidence": True,
                }
            return {
                "id": "test-memory-model",
                "output": [{"type": "message", "content": [{
                    "type": "output_text", "text": json.dumps(answer, ensure_ascii=False),
                }]}],
            }

        with tempfile.TemporaryDirectory() as directory:
            runtime = AgentRuntime(Path(directory) / "world.sqlite3")
            runtime.reset()
            with patch.object(OpenAIResponses, "__init__", return_value=None), patch.object(
                OpenAIResponses, "send", autospec=True, side_effect=fake_send,
            ):
                for variant, scenario in (("bad", "one_off_preference_bad"),
                                          ("good", "one_off_preference")):
                    with self.subTest(variant=variant):
                        run = runtime.create_run(
                            SCENARIO_PROMPTS["memory/one_off_preference"],
                            provider="cloud", stage="memory", scenario=scenario,
                        )
                        self.assertEqual(run["status"], "completed", run.get("error"))
                        trace = run["trace"]
                        model_position = next(i for i, event in enumerate(trace)
                                              if event["kind"] == "model_probe"
                                              and event["data"]["step_ordinal"] == 1)
                        decision_position = next(i for i, event in enumerate(trace)
                                                 if event["kind"] == "memory_decision")
                        memory_position = next(i for i, event in enumerate(trace)
                                               if event["kind"] == "memory")
                        self.assertLess(model_position, decision_position)
                        self.assertLess(decision_position, memory_position)
                        proposal = trace[model_position]["data"]["parsed_answer"]
                        saved = trace[memory_position]["data"]["candidate"]
                        for field in ("fact", "source_id", "scope", "expires_at"):
                            self.assertEqual(saved[field], proposal[field])
                        self.assertEqual(proposal, decisions[variant])
                        self.assertEqual(trace[memory_position]["data"]["model_action"], proposal["action"])
                        self.assertEqual(
                            next(event["data"]["mode"] for event in trace
                                 if event["kind"] == "model_probe"
                                 and event["data"]["step_ordinal"] == 2),
                            "not_called",
                        )


if __name__ == "__main__":
    unittest.main()
