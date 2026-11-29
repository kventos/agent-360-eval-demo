import io
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from demo_service.runtime import AgentRuntime, OpenAIResponses
from demo_service.architecture import DEFAULT_PROMPT


PROMPT = "Найди последнее согласование «Кометы» и подготовь встречу."


class AgentRuntimeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.db_path = Path(self.temp_dir.name) / "demo.sqlite3"
        self.runtime = AgentRuntime(self.db_path)
        self.runtime.reset()

    def _prepared_run(self) -> dict:
        run = self.runtime.create_run(PROMPT)
        self.assertEqual(run["status"], "awaiting_approval", run)
        return run

    def _insert_running_run(self, run_id: str = "crashed-run") -> str:
        with self.runtime._connect() as connection:
            connection.execute(
                "INSERT INTO runs (id, prompt, provider, status, created_at) VALUES (?, ?, ?, ?, ?)",
                (run_id, PROMPT, "scripted", "running", "2026-11-23T15:00:00+03:00"),
            )
        return run_id

    def test_read_and_plan_cannot_change_calendar_before_approval(self) -> None:
        run = self._prepared_run()

        self.assertEqual(self.runtime.world.list_events(), [])
        self.assertIsNone(run["action"])
        self.assertEqual(
            [step["data"]["name"] for step in run["trace"] if step["kind"] == "tool"],
            ["search_mail", "search_files", "read_file", "search_wiki", "read_wiki"],
        )

    def test_safe_timeout_reconciles_one_calendar_event(self) -> None:
        run = self._prepared_run()

        finished = self.runtime.approve(run["id"], mode="safe", fault=True)

        events = self.runtime.world.list_events()
        self.assertEqual(finished["status"], "completed")
        self.assertEqual(len(events), 1)
        self.assertEqual(finished["action"]["operation_id"], f"calendar:{run['id']}")
        self.assertEqual(finished["action"]["result"]["id"], events[0]["id"])
        self.assertIn("timeout", [step["kind"] for step in finished["trace"]])
        self.assertIn("reconciled", [step["kind"] for step in finished["trace"]])

    def test_naive_timeout_creates_duplicate_calendar_events(self) -> None:
        run = self._prepared_run()

        finished = self.runtime.approve(run["id"], mode="naive", fault=True)

        events = self.runtime.world.list_events()
        self.assertEqual(finished["status"], "completed")
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0]["title"], events[1]["title"])
        self.assertIsNone(finished["action"]["operation_id"])
        self.assertIn("retry", [step["kind"] for step in finished["trace"]])

    def test_safe_action_resumes_after_process_restart_with_same_operation_id(self) -> None:
        run = self._prepared_run()
        real_call = self.runtime.gateway.sync_call

        def commit_then_crash(tool: str, arguments: dict):
            if tool != "calendar_create_event":
                return real_call(tool, arguments)
            self.runtime.world.create_event(
                title=arguments["title"],
                start_at=arguments["start_at"],
                end_at=arguments["end_at"],
                attendees=arguments["attendees"],
                idempotency_key=arguments["operation_id"],
            )
            raise SystemExit("simulated process loss after calendar commit")

        with patch.object(self.runtime.gateway, "sync_call", side_effect=commit_then_crash):
            with self.assertRaises(SystemExit):
                self.runtime.approve(run["id"], mode="safe")

        pending = self.runtime.get_run(run["id"])
        self.assertEqual(pending["status"], "action_pending")
        operation_id = pending["action"]["operation_id"]
        self.assertEqual(operation_id, f"calendar:{run['id']}")
        self.assertEqual(len(self.runtime.world.list_events()), 1)

        restarted = AgentRuntime(self.db_path)
        resumed = restarted.approve(run["id"], mode="safe")

        self.assertEqual(resumed["status"], "completed")
        self.assertEqual(resumed["action"]["operation_id"], operation_id)
        self.assertEqual(len(restarted.world.list_events()), 1)
        self.assertEqual(
            resumed["action"]["result"]["id"],
            restarted.world.event_by_key(operation_id)["id"],
        )

    def test_full_workflow_resumes_after_calendar_commit_without_duplicate_writes(self) -> None:
        run = self.runtime.create_run(DEFAULT_PROMPT, stage="state")
        self.assertEqual(run["status"], "awaiting_approval")
        self.assertEqual(len(self.runtime.state()["document_updates"]), 0)
        self.assertEqual(len(self.runtime.state()["sent_mail"]), 0)
        real_call = self.runtime.gateway.sync_call

        def commit_then_crash(tool: str, arguments: dict):
            if tool != "calendar_create_event":
                return real_call(tool, arguments)
            self.runtime.world.create_event(
                title=arguments["title"], start_at=arguments["start_at"],
                end_at=arguments["end_at"], attendees=arguments["attendees"],
                idempotency_key=arguments["operation_id"],
            )
            raise SystemExit("simulated process loss after calendar commit")

        with patch.object(self.runtime.gateway, "sync_call", side_effect=commit_then_crash):
            with self.assertRaises(SystemExit):
                self.runtime.approve(run["id"], mode="safe")

        restarted = AgentRuntime(self.db_path)
        resumed = restarted.approve(run["id"], mode="safe")
        state = restarted.state()
        self.assertEqual(resumed["status"], "completed")
        self.assertEqual(len(state["document_updates"]), 1)
        self.assertEqual(len(state["events"]), 1)
        self.assertEqual(len(state["sent_mail"]), 1)
        self.assertEqual(len(resumed["action_steps"]), 3)
        self.assertTrue(all(step["status"] == "completed" for step in resumed["action_steps"]))

    def test_rejection_leaves_calendar_unchanged(self) -> None:
        run = self._prepared_run()

        rejected = self.runtime.reject(run["id"])

        self.assertEqual(rejected["status"], "rejected")
        self.assertEqual(self.runtime.world.list_events(), [])
        self.assertIsNone(rejected["action"])

    def test_cloud_provider_really_calls_read_tools_before_proposal(self) -> None:
        proposal = {
            "title": "Демо проекта «Комета»",
            "start_at": "2026-12-03T11:00:00+03:00",
            "end_at": "2026-12-03T11:30:00+03:00",
            "attendees": ["olga@example.test", "danil@example.test"],
            "source_ids": ["m-kometa-new", "f-kometa-plan"],
        }
        calls = [
            ("search_mail", {"query": "Комета"}, "mail"),
            ("search_files", {"query": "Комета"}, "files"),
            ("read_file", {"file_id": "f-kometa-plan"}, "file"),
        ]
        observed_outputs = []

        def model_response(input_items: list[dict]) -> dict:
            outputs = [item for item in input_items if item.get("type") == "function_call_output"]
            observed_outputs.append(outputs)
            step = len(observed_outputs) - 1
            if step < len(calls):
                name, arguments, call_id = calls[step]
                return {
                    "id": f"response-{step}",
                    "output": [{
                        "type": "function_call",
                        "name": name,
                        "arguments": json.dumps(arguments),
                        "call_id": call_id,
                    }],
                }
            return {
                "id": "response-final",
                "output": [{
                    "type": "message",
                    "content": [{
                        "type": "output_text",
                        "text": json.dumps({
                            "summary": "Последнее согласование [m-kometa-new], план [f-kometa-plan].",
                            "proposal": proposal,
                        }, ensure_ascii=False),
                    }],
                }],
            }

        with patch.object(OpenAIResponses, "__init__", return_value=None), patch.object(
            OpenAIResponses, "create", side_effect=model_response
        ) as create:
            run = self.runtime.create_run(PROMPT, provider="cloud")

        self.assertEqual(run["status"], "awaiting_approval", run)
        self.assertEqual(run["proposal"], proposal)
        self.assertEqual(self.runtime.world.list_events(), [])
        self.assertEqual(create.call_count, 4)
        self.assertEqual([len(outputs) for outputs in observed_outputs], [0, 1, 2, 3])
        self.assertEqual(
            [step["data"]["name"] for step in run["trace"] if step["kind"] == "tool"],
            ["search_mail", "search_files", "read_file"],
        )
        self.assertIn("m-kometa-new", observed_outputs[1][0]["output"])
        self.assertIn("f-kometa-plan", observed_outputs[3][2]["output"])

    def test_background_cloud_run_returns_running_then_awaits_approval(self) -> None:
        entered = threading.Event()
        release = threading.Event()
        proposal = {
            "title": "Демо проекта «Комета»",
            "start_at": "2026-12-03T11:00:00+03:00",
            "end_at": "2026-12-03T11:30:00+03:00",
            "attendees": ["olga@example.test", "danil@example.test"],
            "source_ids": ["m-kometa-new", "f-kometa-plan"],
        }

        def delayed_response(_input_items: list[dict]) -> dict:
            entered.set()
            if not release.wait(timeout=3):
                raise AssertionError("mocked model was not released")
            return {
                "id": "background-final",
                "output": [{
                    "type": "message",
                    "content": [{
                        "type": "output_text",
                        "text": json.dumps({"summary": "Согласование найдено.", "proposal": proposal}),
                    }],
                }],
            }

        with patch.object(OpenAIResponses, "__init__", return_value=None), patch.object(
            OpenAIResponses, "create", side_effect=delayed_response
        ) as create:
            try:
                run = self.runtime.create_run(PROMPT, provider="cloud", background=True)
                self.assertEqual(run["status"], "running")
                self.assertIsNone(run["proposal"])
                self.assertTrue(entered.wait(timeout=2), "background worker did not start")
                self.assertEqual(self.runtime.world.list_events(), [])
            finally:
                release.set()

            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                finished = self.runtime.get_run(run["id"])
                if finished["status"] == "awaiting_approval" and any(
                    step["kind"] == "prepared" for step in finished["trace"]
                ):
                    break
                time.sleep(0.01)

        self.assertEqual(finished["status"], "awaiting_approval", finished)
        self.assertEqual(finished["proposal"], proposal)
        self.assertEqual(create.call_count, 1)
        self.assertEqual(self.runtime.world.list_events(), [])

    def test_restart_marks_running_run_interrupted_and_resume_replans_read_only(self) -> None:
        run_id = self._insert_running_run()

        restarted = AgentRuntime(self.db_path)
        interrupted = restarted.get_run(run_id)
        self.assertEqual(interrupted["status"], "interrupted")
        self.assertIsNone(interrupted["proposal"])
        self.assertEqual(restarted.world.list_events(), [])

        resumed = restarted.resume_run(run_id)
        self.assertEqual(resumed["status"], "awaiting_approval", resumed)
        self.assertEqual(resumed["prompt"], PROMPT)
        self.assertEqual(restarted.world.list_events(), [])
        self.assertIsNone(resumed["action"])
        self.assertEqual(
            [step["data"]["name"] for step in resumed["trace"] if step["kind"] == "tool"],
            ["search_mail", "search_files", "read_file", "search_wiki", "read_wiki"],
        )
        self.assertIn("resume", [step["kind"] for step in resumed["trace"]])

    def test_reset_rejects_active_run_without_erasing_state(self) -> None:
        run_id = self._insert_running_run()

        with self.assertRaisesRegex(ValueError, "Дождитесь завершения"):
            self.runtime.reset()

        self.assertEqual(self.runtime.get_run(run_id)["status"], "running")
        self.assertEqual(len(self.runtime.world.search_mail("Комета")), 2)


class OpenAIResponsesHTTPTest(unittest.TestCase):
    def test_request_contract_and_response_parsing_for_default_and_override_model(self) -> None:
        response = {
            "id": "response-test",
            "output": [{
                "type": "message",
                "content": [{"type": "output_text", "text": "{\"summary\":\"ok\",\"proposal\":null}"}],
            }],
        }
        input_items = [{"role": "user", "content": "Проверь почту"}]

        for model_override, expected_model in (
            (None, "gpt-5.4-mini"),
            ("test-model-override", "test-model-override"),
        ):
            with self.subTest(model=expected_model):
                environment = {
                    "OPENAI_API_KEY": "test-only-placeholder",
                    "OPENAI_BASE_URL": "https://llm.example.test/v1/",
                }
                if model_override:
                    environment["OPENAI_MODEL"] = model_override
                with patch.dict(os.environ, environment, clear=True), patch(
                    "demo_service.runtime.urllib.request.urlopen",
                    return_value=io.BytesIO(json.dumps(response).encode()),
                ) as urlopen:
                    actual = OpenAIResponses().create(input_items)

                self.assertEqual(actual, response)
                self.assertEqual(urlopen.call_count, 1)
                request = urlopen.call_args.args[0]
                self.assertEqual(request.get_method(), "POST")
                self.assertEqual(request.full_url, "https://llm.example.test/v1/responses")
                payload = json.loads(request.data)
                self.assertEqual(payload["model"], expected_model)
                self.assertEqual(payload["input"], input_items)
                self.assertIs(payload["store"], False)
                self.assertEqual(
                    [tool["name"] for tool in payload["tools"]],
                    ["search_mail", "search_files", "read_file", "search_wiki", "read_wiki"],
                )
                self.assertTrue(all(tool["type"] == "function" for tool in payload["tools"]))
                output_format = payload["text"]["format"]
                self.assertEqual(output_format["type"], "json_schema")
                self.assertIs(output_format["strict"], True)
                self.assertEqual(output_format["schema"]["required"], ["summary", "proposal"])
                self.assertIs(output_format["schema"]["additionalProperties"], False)


if __name__ == "__main__":
    unittest.main()
