"""The memory choice is a structured model proposal, not a scripted write."""

from __future__ import annotations

import json
import unittest

from demo_service.memory_decision import (
    MemoryDecisionError,
    build_memory_decision_payload,
    parse_memory_decision_response,
)


OBSERVATION = {
    "source_id": "m-kometa-new",
    "service": "mail",
    "subject": "Демо проекта Комета",
    "body": "Демо проекта Комета состоится 3 декабря 2026 года в 11:00.",
}


def _response(decision: dict) -> dict:
    return {"output": [{"type": "message", "content": [{
        "type": "output_text", "text": json.dumps(decision, ensure_ascii=False),
    }]}]}


class MemoryDecisionTests(unittest.TestCase):
    def test_policies_receive_same_source_but_ask_for_different_scope(self) -> None:
        prompt = "Запомни дату демо Кометы"
        bad = build_memory_decision_payload(prompt, OBSERVATION, protected=False)
        good = build_memory_decision_payload(prompt, OBSERVATION, protected=True)

        self.assertEqual(bad["input"], good["input"])
        self.assertIn("одну встречу", bad["instructions"])
        self.assertIn("постоянной личной привычки", bad["instructions"])
        self.assertIn("факт проекта", good["instructions"])
        self.assertNotIn("user_global", bad["input"][0]["content"])
        self.assertNotIn("rejected_as_preference", good["input"][0]["content"])
        self.assertEqual(bad["text"]["format"]["name"], "memory_decision")
        self.assertFalse(bad["store"])

    def test_parser_accepts_model_choice_and_rejects_malformed_decisions(self) -> None:
        decision = {
            "action": "save_project_fact",
            "fact": "Демо Кометы назначено на 3 декабря 2026 года в 11:00",
            "source_id": "m-kometa-new",
            "scope": "project:kometa",
            "expires_at": "2026-12-04T00:00:00+03:00",
            "reason": "Дата относится к одной встрече, а не к привычке",
        }
        self.assertEqual(parse_memory_decision_response(_response(decision)), decision)
        bad = {**decision, "action": "save_preference", "scope": "user_global", "expires_at": None}
        self.assertEqual(parse_memory_decision_response(_response(bad)), bad)
        for invalid in (
            {**decision, "action": "ignore"},
            {**decision, "source_id": ""},
            {**decision, "expires_at": "завтра"},
            {**decision, "expires_at": "2026-12-04T00:00:00"},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(MemoryDecisionError):
                parse_memory_decision_response(_response(invalid))
        with self.assertRaises(MemoryDecisionError):
            parse_memory_decision_response({"status": "incomplete", "output": _response(decision)["output"]})


if __name__ == "__main__":
    unittest.main()
