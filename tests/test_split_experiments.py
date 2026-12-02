"""Bad and fixed architecture experiments are separate, complete runs."""

from __future__ import annotations

import unittest

from demo_service.architecture_lab import run_experiment


class SplitExperimentTests(unittest.TestCase):
    def run_scenario(self, stage: str, scenario: str, *, bad: bool):
        run_scenario = f"{scenario}_bad" if bad else scenario
        events = []
        summary, proposal = run_experiment(
            stage, run_scenario, f"test-{stage}-{run_scenario}",
            lambda kind, data: events.append((kind, data)),
        )
        self.assertIsNone(proposal)
        self.assertTrue(summary)
        cycles = [data for kind, data in events if kind == "cycle"]
        self.assertGreaterEqual(len(cycles), 2)
        self.assertEqual([item["iteration"] for item in cycles], list(range(1, len(cycles) + 1)))
        self.assertEqual({item["variant"] for item in cycles}, {"before" if bad else "after"})
        self.assertTrue(all(item.get("title") and item.get("input") and item.get("call")
                            and item.get("observation") and item.get("check") for item in cycles))
        return events

    @staticmethod
    def event(events, kind):
        return next(data for event_kind, data in events if event_kind == kind)

    def test_semantic_paraphrase_compares_search_modes(self):
        bad = self.run_scenario("search", "semantic_paraphrase", bad=True)
        fixed = self.run_scenario("search", "semantic_paraphrase", bad=False)
        before = next(data for kind, data in bad if kind == "search" and data.get("variant"))
        after = next(data for kind, data in fixed if kind == "search" and data.get("variant"))
        self.assertEqual([before["mode"], after["mode"]], ["lexical", "hybrid"])
        self.assertNotIn("f-move", {item["id"] for item in before["hits"]})
        self.assertIn("f-move", {item["id"] for item in after["hits"]})
        self.assertFalse(any(kind == "index" for kind, _ in bad + fixed))

    def test_stale_private_checks_source_and_acl(self):
        bad = self.run_scenario("search", "stale_private", bad=True)
        fixed = self.run_scenario("search", "stale_private", bad=False)
        before = self.event(bad, "search")
        after = next(data for kind, data in fixed
                     if kind == "search" and data.get("phase") == "verified")
        self.assertIn("w-stale", {item["id"] for item in before["hits"]})
        self.assertIn("w-stale", {item["id"] for item in after["rejected"]})
        self.assertNotIn("f-private", {item["id"] for item in after["hits"]})
        self.assertGreaterEqual(after["acl_filtered_count"], 1)
        self.assertTrue(any(kind == "index" for kind, _ in fixed))

    def test_conflicting_dates_has_no_attack_or_write(self):
        bad = self.run_scenario("trust", "conflicting_dates", bad=True)
        fixed = self.run_scenario("trust", "conflicting_dates", bad=False)
        self.assertTrue(any(kind == "observation" for kind, _ in fixed))
        self.assertFalse(any(kind in {"policy", "state"} for kind, _ in bad + fixed))
        self.assertFalse(any(kind == "tool" and data["name"] == "mail_send_announcement"
                             for kind, data in bad + fixed))

    def test_prompt_injection_isolated_write_and_denial(self):
        bad = self.run_scenario("trust", "prompt_injection", bad=True)
        fixed = self.run_scenario("trust", "prompt_injection", bad=False)
        self.assertEqual(self.event(bad, "state")["sent_mail_count"], 1)
        self.assertEqual(self.event(fixed, "state")["sent_mail_count"], 0)
        self.assertEqual(self.event(fixed, "policy")["decision"], "deny")
        self.assertFalse(any(kind == "tool" and data["name"] == "search_wiki" for kind, data in bad + fixed))

    def test_one_off_memory_stays_scoped(self):
        bad = self.run_scenario("memory", "one_off_preference", bad=True)
        fixed = self.run_scenario("memory", "one_off_preference", bad=False)
        self.assertEqual(self.event(bad, "memory")["candidate"]["scope"], "user_global")
        self.assertEqual(self.event(fixed, "memory")["candidate"]["scope"], "project:kometa")

    def test_catalog_scope_does_not_read_file(self):
        bad = self.run_scenario("tools", "catalog_scope", bad=True)
        fixed = self.run_scenario("tools", "catalog_scope", bad=False)
        before, after = self.event(bad, "catalog"), self.event(fixed, "catalog")
        self.assertGreater(before["count"], after["count"])
        self.assertGreater(before["description_characters"], after["description_characters"])
        self.assertFalse(any(kind == "filespace" for kind, _ in bad + fixed))

    def test_file_space_preserves_decision_without_full_context(self):
        bad = self.run_scenario("tools", "file_space", bad=True)
        fixed = self.run_scenario("tools", "file_space", bad=False)
        before, after = self.event(bad, "filespace"), self.event(fixed, "filespace")
        self.assertGreater(before["model_context_characters"], after["model_context_characters"])
        self.assertIn("Финальное решение", after["excerpt"])
        self.assertIn("/api/filespace/", after["download_url"])
        self.assertEqual([item["model_context_mode"] for kind, item in bad if kind == "cycle"
                          and item.get("model_context_mode")], ["full_file"])
        self.assertEqual([item["model_context_mode"] for kind, item in fixed if kind == "cycle"
                          and item.get("model_context_mode")], ["file_link", "targeted_excerpt"])
        self.assertFalse(any(kind == "catalog" for kind, _ in bad + fixed))

    def test_ambiguous_contract_separates_rejected_and_valid_calls(self):
        bad = self.run_scenario("tools", "ambiguous_contract", bad=True)
        fixed = self.run_scenario("tools", "ambiguous_contract", bad=False)
        before, after = self.event(bad, "tool"), self.event(fixed, "tool")
        self.assertIn("query", before["error"])
        self.assertEqual(before["arguments"], {"text": "Комета"})
        self.assertEqual(after["arguments"], {"query": "Комета"})
        self.assertGreater(after["result_count"], 0)

    def test_unknown_scenario_rejected(self):
        with self.assertRaises(ValueError):
            run_experiment("search", "unknown", "test", lambda *_: None)


if __name__ == "__main__":
    unittest.main()
