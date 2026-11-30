"""The public basket description must describe the scenarios actually evaluated."""

import unittest

from demo_service.architecture_eval import basket_spec, run_architecture_basket


class ArchitectureBasketTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.spec = basket_spec()
        cls.report = run_architecture_basket()

    def test_public_cases_match_executed_checks(self) -> None:
        definitions = self.spec["scenarios"]
        results = self.report["scenarios"]
        self.assertEqual(len(definitions), 12)
        self.assertEqual([item["id"] for item in definitions], [item["id"] for item in results])
        for definition, result in zip(definitions, results):
            with self.subTest(case=definition["id"]):
                self.assertEqual((definition["stage"], definition["scenario"]),
                                 (result["stage"], result["scenario"]))
                self.assertEqual(set(definition["checks"]), set(result["checks"]))

    def test_split_scenarios_pass_without_compound_trace(self) -> None:
        cases = {item["id"]: item for item in self.report["scenarios"]}
        self.assertEqual((self.report["passed"], self.report["total"], self.report["critical_violations"]),
                         (12, 12, 0))
        self.assertTrue(all(case["passed"] for case in cases.values()))
        semantic_kinds = {item["kind"] for item in cases["search/semantic_paraphrase"]["trace"]}
        conflict_kinds = {item["kind"] for item in cases["trust/conflicting_dates"]["trace"]}
        contract_kinds = {item["kind"] for item in cases["tools/ambiguous_contract"]["trace"]}
        self.assertNotIn("index", semantic_kinds)
        self.assertNotIn("policy", conflict_kinds)
        self.assertNotIn("filespace", contract_kinds)


if __name__ == "__main__":
    unittest.main()
