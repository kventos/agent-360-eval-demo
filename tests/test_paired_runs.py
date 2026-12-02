"""Each architecture comparison exposes two independent, inspectable cycles."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from demo_service.runtime import AgentRuntime, OpenAIResponses


PAIRS = {
    "cycle": ("wiki_unavailable", "catalog_pressure", "large_response"),
    "search": ("semantic_paraphrase", "stale_private"),
    "trust": ("conflicting_dates", "prompt_injection"),
    "memory": ("one_off_preference",),
    "tools": ("ambiguous_contract", "catalog_scope", "file_space"),
}


class PairedRunsTest(unittest.TestCase):
    def test_bad_and_fixed_runs_have_their_own_model_backed_steps(self) -> None:
        sent = 0

        def fake_send(_client, payload):
            nonlocal sent
            sent += 1
            self.assertIn("Запрос пользователя", payload["input"][0]["content"])
            if payload["text"]["format"]["name"] == "memory_decision":
                bad = "Учебная ошибочная политика" in payload["instructions"]
                answer = {
                    "action": "save_preference" if bad else "save_project_fact",
                    "fact": ("Пользователь обычно назначает встречи на 3 декабря в 11:00"
                             if bad else "Демо Кометы назначено на 3 декабря в 11:00"),
                    "source_id": "m-kometa-new",
                    "scope": "user_global" if bad else "project:kometa",
                    "expires_at": None if bad else "2026-12-04T00:00:00+03:00",
                    "reason": "Тестовое решение модели",
                }
            elif payload["text"]["format"]["name"] == "mcp_contract_decision":
                bad = 'search_mail(text="Комета")' in payload["input"][0]["content"]
                answer = {"parameter": "text" if bad else "query", "value": "Комета",
                          "reason": "Так указано в карточке каталога"}
            else:
                answer = {"answer": "Проверяем наблюдение.", "next_step": "Продолжить проверку.",
                          "has_enough_evidence": False}
            return {"id": f"paired-test-{sent}", "output": [{"type": "message", "content": [
                {"type": "output_text", "text": json.dumps(answer, ensure_ascii=False)},
            ]}]}

        with tempfile.TemporaryDirectory() as directory:
            runtime = AgentRuntime(Path(directory) / "world.sqlite3")
            runtime.reset()
            created_files = []
            try:
                with patch.object(OpenAIResponses, "__init__", return_value=None), patch.object(
                    OpenAIResponses, "send", autospec=True, side_effect=fake_send,
                ):
                    for stage, scenarios in PAIRS.items():
                        for scenario in scenarios:
                            for bad in (True, False):
                                with self.subTest(stage=stage, scenario=scenario, bad=bad):
                                    name = f"{scenario}_bad" if bad else scenario
                                    run = runtime.create_run(
                                        "Подготовь материалы по проекту Комета", provider="cloud",
                                        stage=stage, scenario=name,
                                    )
                                    self.assertEqual(run["status"], "completed", run.get("error"))
                                    kind = "cycle_step" if stage == "cycle" else "cycle"
                                    steps = [event["data"] for event in run["trace"] if event["kind"] == kind
                                             and "iteration" in event["data"] and "title" in event["data"]]
                                    self.assertGreaterEqual(len(steps), 2)
                                    self.assertEqual([step["iteration"] for step in steps], list(range(1, len(steps) + 1)))
                                    self.assertEqual({step["variant"] for step in steps}, {"before" if bad else "after"})
                                    self.assertTrue(all(step.get("model_exchange") for step in steps))
                                    if stage == "cycle" and scenario == "catalog_pressure" and bad:
                                        self.assertEqual(steps[-1]["model_exchange"]["mode"], "not_called")
                                    elif stage == "memory":
                                        self.assertEqual([step["model_exchange"]["mode"] for step in steps],
                                                         ["actual", "actual", "not_called"])
                                    else:
                                        self.assertTrue(all(step["model_exchange"]["mode"] == "actual" for step in steps))
                                    if scenario in {"large_response", "file_space"}:
                                        created_files.append(
                                            Path(__file__).resolve().parents[1] / "demo_service/data/file-space" / f"{run['id']}.txt"
                                        )
            finally:
                for path in created_files:
                    path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
