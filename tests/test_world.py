import tempfile
import unittest
from pathlib import Path

from demo_service.world import DemoWorld


class DemoWorldTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.world = DemoWorld(Path(self.temp_dir.name) / "world.sqlite3")
        self.world.reset()

    def test_fixture_has_latest_agreement_and_plan(self) -> None:
        mail = self.world.search_mail("Комета")
        self.assertEqual([message["id"] for message in mail], ["m-kometa-new", "m-kometa-old"])
        self.assertIn("3 декабря", mail[0]["body"])
        files = self.world.search_files("Комета")
        self.assertEqual([file["id"] for file in files], ["f-kometa-plan"])
        self.assertIn("подтверждения", self.world.read_file("f-kometa-plan")["content"])

    def test_timeout_occurs_after_commit_and_same_key_recovers(self) -> None:
        kwargs = {
            "title": "Демо Кометы",
            "start_at": "2026-12-03T11:00:00+03:00",
            "end_at": "2026-12-03T11:30:00+03:00",
            "attendees": ["olga@example.test", "danil@example.test"],
            "idempotency_key": "run-1:create-kometa-meeting",
        }
        with self.assertRaises(TimeoutError):
            self.world.create_event(**kwargs, timeout_after_commit=True)
        self.assertEqual(len(self.world.list_events()), 1)
        recovered = self.world.create_event(**kwargs, timeout_after_commit=True)
        self.assertEqual(recovered["id"], self.world.event_by_key(kwargs["idempotency_key"])["id"])
        self.assertEqual(len(self.world.list_events()), 1)

    def test_keyless_retry_creates_duplicate(self) -> None:
        kwargs = {
            "title": "Демо Кометы",
            "start_at": "2026-12-03T11:00:00+03:00",
            "end_at": "2026-12-03T11:30:00+03:00",
            "attendees": ["olga@example.test", "danil@example.test"],
        }
        with self.assertRaises(TimeoutError):
            self.world.create_event(**kwargs, timeout_after_commit=True)
        self.world.create_event(**kwargs)
        self.assertEqual(len(self.world.list_events()), 2)

    def test_same_key_with_different_payload_is_rejected(self) -> None:
        kwargs = {
            "title": "Демо Кометы",
            "start_at": "2026-12-03T11:00:00+03:00",
            "end_at": "2026-12-03T11:30:00+03:00",
            "attendees": ["olga@example.test", "danil@example.test"],
            "idempotency_key": "one-action",
        }
        self.world.create_event(**kwargs)
        with self.assertRaises(ValueError):
            self.world.create_event(**{**kwargs, "title": "Другая встреча"})

    def test_reset_restores_seed_and_removes_events(self) -> None:
        self.world.create_event("Встреча", "start", "end", [])
        self.world.reset()
        self.assertEqual(self.world.list_events(), [])
        self.assertEqual(len(self.world.search_mail("Комета")), 2)


if __name__ == "__main__":
    unittest.main()
