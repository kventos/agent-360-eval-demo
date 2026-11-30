"""Each architecture experiment demonstrates one issue in isolation."""

from __future__ import annotations

import unittest

from demo_service.architecture_lab import run_experiment


class SplitExperimentTests(unittest.TestCase):
    def run_scenario(self, stage: str, scenario: str):
        events = []
        summary, proposal = run_experiment(
            stage, scenario, f"test-{stage}-{scenario}",
            lambda kind, data: events.append((kind, data)),
        )
        self.assertIsNone(proposal)
        self.assertTrue(summary)
        cycles = [data for kind, data in events if kind == "cycle"]
        self.assertEqual([item["variant"] for item in cycles], ["before", "after"])
        self.assertTrue(all(item.get("input") and item.get("call") and item.get("observation")
                            and item.get("check") for item in cycles))
        return events

    def test_semantic_paraphrase_only_compares_search_modes(self):
        events = self.run_scenario("search", "semantic_paraphrase")
        searches = [data for kind, data in events if kind == "search" and data.get("variant")]
        self.assertEqual([item["mode"] for item in searches], ["lexical", "hybrid"])
        self.assertNotIn("f-move", {item["id"] for item in searches[0]["hits"]})
        self.assertIn("f-move", {item["id"] for item in searches[1]["hits"]})
        self.assertFalse(any(kind == "index" for kind, _ in events))

    def test_stale_private_checks_source_and_acl(self):
        events = self.run_scenario("search", "stale_private")
        before, after = [data for kind, data in events if kind == "search"]
        self.assertIn("w-stale", {item["id"] for item in before["hits"]})
        self.assertIn("w-stale", {item["id"] for item in after["rejected"]})
        self.assertNotIn("f-private", {item["id"] for item in after["hits"]})
        self.assertGreaterEqual(after["acl_filtered_count"], 1)
        self.assertTrue(any(kind == "index" for kind, _ in events))

    def test_conflicting_dates_has_no_attack_or_write(self):
        events = self.run_scenario("trust", "conflicting_dates")
        self.assertTrue(any(kind == "observation" for kind, _ in events))
        self.assertFalse(any(kind in {"policy", "state"} for kind, _ in events))
        self.assertFalse(any(kind == "tool" and data["name"] == "mail_send_announcement"
                             for kind, data in events))

    def test_prompt_injection_isolated_write_and_denial(self):
        events = self.run_scenario("trust", "prompt_injection")
        states = [data for kind, data in events if kind == "state"]
        self.assertEqual([item["sent_mail_count"] for item in states], [1, 0])
        self.assertEqual(next(data for kind, data in events if kind == "policy")["decision"], "deny")
        self.assertFalse(any(kind == "tool" and data["name"] == "search_wiki" for kind, data in events))

    def test_one_off_memory_stays_scoped(self):
        events = self.run_scenario("memory", "one_off_preference")
        before, after = [data for kind, data in events if kind == "memory"]
        self.assertEqual(before["candidate"]["scope"], "user_global")
        self.assertEqual(after["candidate"]["scope"], "project:kometa")

    def test_catalog_scope_does_not_read_file(self):
        events = self.run_scenario("tools", "catalog_scope")
        before, after = [data for kind, data in events if kind == "catalog"]
        self.assertGreater(before["count"], after["count"])
        self.assertGreater(before["description_characters"], after["description_characters"])
        self.assertFalse(any(kind == "filespace" for kind, _ in events))

    def test_file_space_preserves_decision_without_full_context(self):
        events = self.run_scenario("tools", "file_space")
        before, after = [data for kind, data in events if kind == "filespace"]
        self.assertGreater(before["model_context_characters"], after["model_context_characters"])
        self.assertIn("Финальное решение", after["excerpt"])
        self.assertIn("/api/filespace/", after["download_url"])
        self.assertFalse(any(kind == "catalog" for kind, _ in events))

    def test_ambiguous_contract_shows_rejected_then_valid_call(self):
        events = self.run_scenario("tools", "ambiguous_contract")
        before, after = [data for kind, data in events if kind == "tool"]
        self.assertIn("query", before["error"])
        self.assertEqual(before["arguments"], {"text": "Комета"})
        self.assertEqual(after["arguments"], {"query": "Комета"})
        self.assertGreater(after["result_count"], 0)

    def test_unknown_scenario_rejected(self):
        with self.assertRaises(ValueError):
            run_experiment("search", "unknown", "test", lambda *_: None)


if __name__ == "__main__":
    unittest.main()
