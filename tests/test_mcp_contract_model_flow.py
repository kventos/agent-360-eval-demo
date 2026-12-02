"""The bad MCP call must use the model's chosen argument, not a fixture."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from demo_service.architecture import SCENARIO_PROMPTS
from demo_service.runtime import AgentRuntime, OpenAIResponses


class MCPContractModelFlowTests(unittest.TestCase):
    def test_gateway_receives_model_chosen_argument(self) -> None:
        def fake_send(_client, payload):
            if payload["text"]["format"]["name"] == "mcp_contract_decision":
                bad = 'search_mail(text="Комета")' in payload["input"][0]["content"]
                answer = {"parameter": "text" if bad else "query", "value": "Комета",
                          "reason": "Так указано в описании инструмента"}
            else:
                answer = {"answer": "Проверяю ответ MCP.", "next_step": "Проверить письма.",
                          "has_enough_evidence": False}
            return {"id": "test-mcp-model", "output": [{"type": "message", "content": [{
                "type": "output_text", "text": json.dumps(answer, ensure_ascii=False),
            }]}]}

        with tempfile.TemporaryDirectory() as directory:
            runtime = AgentRuntime(Path(directory) / "world.sqlite3")
            runtime.reset()
            with patch.object(OpenAIResponses, "__init__", return_value=None), patch.object(
                OpenAIResponses, "send", autospec=True, side_effect=fake_send,
            ):
                for bad in (True, False):
                    with self.subTest(bad=bad):
                        scenario = "ambiguous_contract_bad" if bad else "ambiguous_contract"
                        run = runtime.create_run(
                            SCENARIO_PROMPTS["tools/ambiguous_contract"], provider="cloud",
                            stage="tools", scenario=scenario,
                        )
                        self.assertEqual(run["status"], "completed", run.get("error"))
                        trace = run["trace"]
                        model_index = next(i for i, event in enumerate(trace)
                                           if event["kind"] == "model_probe"
                                           and event["data"]["step_ordinal"] == 0)
                        tool_index = next(i for i, event in enumerate(trace)
                                          if event["kind"] == "tool")
                        self.assertLess(model_index, tool_index)
                        choice = trace[model_index]["data"]["parsed_answer"]
                        tool = trace[tool_index]["data"]
                        self.assertEqual(tool["arguments"], {choice["parameter"]: choice["value"]})
                        self.assertEqual(tool["selection_source"], "openai_api")
                        self.assertEqual(choice["parameter"], "text" if bad else "query")
                        self.assertEqual([event["data"]["step_ordinal"] for event in trace
                                          if event["kind"] == "model_probe"], [0, 1, 2])
                        self.assertEqual(tool.get("error") is not None, bad)


if __name__ == "__main__":
    unittest.main()
