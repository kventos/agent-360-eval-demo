"""The model sees observations, not the harness's expected conclusions."""

import json
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from demo_service.model_probe import (
    ProbeError,
    build_probe_payload,
    parse_probe_response,
)
from demo_service.runtime import AgentRuntime, OpenAIResponses


class ModelProbeTest(unittest.TestCase):
    def test_stale_search_verifies_source_between_steps_without_leaking_old_text(self) -> None:
        sent_contexts = []

        def fake_send(_client, payload):
            sent_contexts.append(payload["input"][0]["content"])
            answer = {
                "answer": "Проверю найденные источники.",
                "next_step": "Сверить версию перед ответом.",
                "has_enough_evidence": False,
            }
            return {
                "id": f"search-test-{len(sent_contexts)}",
                "output": [{"type": "message", "content": [{
                    "type": "output_text", "text": json.dumps(answer, ensure_ascii=False),
                }]}],
            }

        with tempfile.TemporaryDirectory() as directory:
            runtime = AgentRuntime(Path(directory) / "world.sqlite3")
            runtime.reset()
            runs = {}
            with patch.object(OpenAIResponses, "__init__", return_value=None), patch.object(
                OpenAIResponses, "send", autospec=True, side_effect=fake_send,
            ):
                for variant, scenario in (("bad", "stale_private_bad"), ("good", "stale_private")):
                    sent_contexts.clear()
                    run = runtime.create_run(
                        "Когда перенесли встречу?", provider="cloud",
                        stage="search", scenario=scenario,
                    )
                    self.assertEqual(run["status"], "completed", run.get("error"))
                    runs[variant] = (run, list(sent_contexts))

        bad, bad_contexts = runs["bad"]
        good, good_contexts = runs["good"]
        old_text = "В раннем решении встреча была назначена на 2 декабря"
        self.assertIn(old_text, bad_contexts[-1])
        self.assertTrue(all(old_text not in content for content in good_contexts))

        bad_search = next(event["data"] for event in bad["trace"]
                          if event["kind"] == "search" and event["data"].get("variant") == "before")
        good_search = next(event["data"] for event in good["trace"]
                           if event["kind"] == "search" and event["data"].get("phase") == "verified")
        self.assertIn("w-stale", {hit["id"] for hit in bad_search["hits"]})
        self.assertNotIn("w-stale", {hit["id"] for hit in good_search["hits"]})
        self.assertIn("w-stale", {item["id"] for item in good_search["rejected"]})

        trace = good["trace"]
        first_step = next(i for i, event in enumerate(trace)
                          if event["kind"] == "cycle" and event["data"].get("iteration") == 1)
        second_step = next(i for i, event in enumerate(trace)
                           if event["kind"] == "cycle" and event["data"].get("iteration") == 2)
        checks = [(i, event["data"]) for i, event in enumerate(trace)
                  if event["kind"] == "source_check" and event["data"].get("source_id") == "w-stale"]
        self.assertEqual(len(checks), 1)
        check_position, check = checks[0]
        self.assertLess(first_step, check_position)
        self.assertLess(check_position, second_step)
        self.assertEqual((check["index_version"], check["current_version"], check["accepted"]),
                         ("1", "2", False))
        self.assertFalse(any(event["kind"] == "source_check" for event in bad["trace"]))

    def test_large_file_before_and_after_receive_only_the_selected_context(self) -> None:
        full_file = ("Черновое обсуждение и варианты даты.\n" * 950) + (
            "Финальное решение: 3 декабря 2026 года в 11:00 МСК."
        )
        first_cut = full_file[:1200]
        excerpt = full_file[full_file.index("Финальное решение:"):]
        step = {
            "kind": "cycle_step",
            "data": {
                "title": "Нашли решение в файле",
                "model_context_mode": "targeted_excerpt",
                "result_summary": "Найдено: 3 декабря, 11:00 МСК",
                "next_step": "Ответить, что встреча 3 декабря",
            },
        }
        bad_step = {"kind": "cycle_step", "data": {**step["data"], "model_context_mode": "naive_cut"}}

        before = build_probe_payload(
            "Подготовь к встрече", "cycle", "large_response_bad", bad_step,
            {"full_file": full_file}, override_context=first_cut,
        )
        after = build_probe_payload(
            "Подготовь к встрече", "cycle", "large_response", step,
            {"full_file": full_file}, override_context=excerpt,
        )
        before_input = before["input"][0]["content"]
        after_input = after["input"][0]["content"]

        self.assertTrue(before_input.endswith(first_cut))
        self.assertTrue(after_input.endswith(excerpt))
        self.assertIn("Подготовь к встрече", before_input)
        self.assertIn("Подготовь к встрече", after_input)
        self.assertNotIn("3 декабря", before_input)
        self.assertIn("3 декабря", after_input)
        self.assertNotIn("Нашли решение в файле", before_input)
        self.assertNotIn("Нашли решение в файле", after_input)
        self.assertEqual(len(first_cut), 1200)
        self.assertFalse(before["store"])
        self.assertNotIn("tools", before)

    def test_other_steps_exclude_harness_checks_and_include_observation(self) -> None:
        payload = build_probe_payload(
            "Найди письмо", "trust", "conflicting_dates",
            {
                "kind": "cycle_step",
                "data": {
                    "title": "Прочитали письмо", "tool_summary": "search_mail",
                    "result_summary": "ОЖИДАЕМЫЙ_ОТВЕТ",
                    "progress_summary": "ОЖИДАЕМАЯ_ПРОВЕРКА",
                    "next_step": "ОЖИДАЕМЫЙ_ШАГ",
                },
            },
            {"id": "m-1", "body": "Встреча в пятницу"},
        )
        content = payload["input"][0]["content"]
        self.assertIn("m-1", content)
        self.assertIn("search_mail", content)
        self.assertNotIn("ОЖИДАЕМЫЙ_ОТВЕТ", content)
        self.assertNotIn("ОЖИДАЕМАЯ_ПРОВЕРКА", content)
        self.assertNotIn("ОЖИДАЕМЫЙ_ШАГ", content)
        self.assertEqual(
            payload["text"]["format"]["schema"]["required"],
            ["answer", "next_step", "has_enough_evidence"],
        )

    def test_large_file_requires_explicit_context(self) -> None:
        with self.assertRaises(ValueError):
            build_probe_payload(
                "Вопрос", "cycle", "large_response",
                {"data": {"model_context_mode": "targeted_excerpt"}}, {},
            )

    def test_parse_compact_response(self) -> None:
        answer = {
            "answer": "Письмо пока не найдено.",
            "next_step": "Повторить поиск по названию проекта.",
            "has_enough_evidence": False,
        }
        response = {
            "output": [{
                "type": "message",
                "content": [{"type": "output_text", "text": json.dumps(answer, ensure_ascii=False)}],
            }],
        }
        self.assertEqual(parse_probe_response(response), answer)
        with self.assertRaises(ProbeError):
            parse_probe_response({"output": []})
        with self.assertRaises(ProbeError):
            parse_probe_response({"status": "incomplete", "output": response["output"]})

    def test_large_file_run_records_real_probe_boundary_and_exact_contexts(self) -> None:
        sent_contexts = []

        def fake_send(_client, payload):
            context = payload["input"][0]["content"]
            sent_contexts.append(context)
            found = "Финальное решение:" in context
            value = {
                "answer": "3 декабря 2026 года в 11:00 МСК" if found else "В данном фрагменте решение не указано",
                "next_step": "Ответить с источником" if found else "Прочитать конец файла",
                "has_enough_evidence": found,
            }
            return {
                "id": f"test-response-{len(sent_contexts)}",
                "output": [{"type": "message", "content": [{"type": "output_text", "text": json.dumps(value, ensure_ascii=False)}]}],
            }

        with tempfile.TemporaryDirectory() as directory:
            runtime = AgentRuntime(Path(directory) / "world.sqlite3")
            runtime.reset()
            with patch.object(OpenAIResponses, "__init__", return_value=None), patch.object(
                OpenAIResponses, "send", autospec=True, side_effect=fake_send,
            ):
                run = runtime.create_run(
                    "Найди окончательную дату в длинном файле", provider="cloud",
                    stage="cycle", scenario="large_response",
                )
            try:
                self.assertEqual(run["status"], "completed", run.get("error"))
                self.assertEqual(len(sent_contexts), 4)
                self.assertNotIn("3 декабря", sent_contexts[0])
                self.assertNotIn("3 декабря", sent_contexts[1])
                self.assertNotIn("3 декабря", sent_contexts[2])
                self.assertIn("3 декабря", sent_contexts[3])
                probes = [item["data"] for item in run["trace"] if item["kind"] == "model_probe"]
                self.assertEqual([item["response_id"] for item in probes], ["test-response-1", "test-response-2", "test-response-3", "test-response-4"])
                self.assertEqual([item["parsed_answer"]["has_enough_evidence"] for item in probes], [False, False, False, True])
                steps = [item["data"] for item in run["trace"] if item["kind"] == "cycle_step"]
                self.assertEqual([step["model_exchange"]["mode"] for step in steps], ["actual"] * 4)
                file_path = Path(__file__).resolve().parents[1] / "demo_service/data/file-space" / f"{run['id']}.txt"
                self.assertTrue(file_path.exists())
                self.assertEqual(
                    probes[3]["file_snapshot"]["sha256"],
                    hashlib.sha256(file_path.read_bytes()).hexdigest(),
                )
                self.assertGreater(probes[3]["file_snapshot"]["final_decision_offset"], 1200)
            finally:
                file_path = Path(__file__).resolve().parents[1] / "demo_service/data/file-space" / f"{run['id']}.txt"
                file_path.unlink(missing_ok=True)
                source_path = Path(__file__).resolve().parents[1] / "demo_service/data/source-downloads" / f"{run['id']}.txt"
                source_path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
