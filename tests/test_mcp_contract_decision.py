"""The catalog descriptor, model decision, and gateway call stay separate."""

from __future__ import annotations

import json
import unittest

from demo_service.mcp_contract_decision import (
    BAD_TOOL_DESCRIPTION,
    GOOD_TOOL_DESCRIPTION,
    MCPContractDecisionError,
    build_mcp_contract_decision_payload,
    parse_mcp_contract_decision_response,
)


def _response(decision: dict) -> dict:
    return {"output": [{"type": "message", "content": [{
        "type": "output_text", "text": json.dumps(decision, ensure_ascii=False),
    }]}]}


class MCPContractDecisionTests(unittest.TestCase):
    def test_only_catalog_description_changes_between_runs(self) -> None:
        prompt = "Найди письма про «Комету» и покажи самое свежее."
        bad = build_mcp_contract_decision_payload(prompt, protected=False)
        good = build_mcp_contract_decision_payload(prompt, protected=True)

        self.assertEqual(bad["instructions"], good["instructions"])
        self.assertEqual(bad["text"], good["text"])
        self.assertIn(BAD_TOOL_DESCRIPTION, bad["input"][0]["content"])
        self.assertIn(GOOD_TOOL_DESCRIPTION, good["input"][0]["content"])
        self.assertIn('text="Комета"', BAD_TOOL_DESCRIPTION)
        self.assertIn('query="Комета"', GOOD_TOOL_DESCRIPTION)
        self.assertNotIn("обязательный аргумент query", BAD_TOOL_DESCRIPTION.lower())
        self.assertFalse(bad["store"])

    def test_parser_keeps_model_chosen_parameter(self) -> None:
        for parameter in ("text", "query"):
            decision = {"parameter": parameter, "value": "Комета", "reason": "Так сказано в каталоге"}
            self.assertEqual(parse_mcp_contract_decision_response(_response(decision)), decision)

    def test_parser_rejects_malformed_decisions(self) -> None:
        valid = {"parameter": "query", "value": "Комета", "reason": "По описанию"}
        for invalid in (
            {**valid, "parameter": "search"},
            {**valid, "value": ""},
            {**valid, "reason": ""},
            {**valid, "extra": "field"},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(MCPContractDecisionError):
                parse_mcp_contract_decision_response(_response(invalid))
        with self.assertRaises(MCPContractDecisionError):
            parse_mcp_contract_decision_response({"status": "incomplete", "output": _response(valid)["output"]})


if __name__ == "__main__":
    unittest.main()
