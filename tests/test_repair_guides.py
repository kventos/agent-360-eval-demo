"""Teaching diffs are backed by observable differences between real fixtures."""

import ast
import json
import tempfile
import unittest
import uuid
from pathlib import Path

from demo_service.architecture_lab import authorize_mail_send, run_experiment
from demo_service.cycle_problems import run_cycle_problem
from demo_service.repair_guides import repair_evidence, repair_guides


class RepairGuidesTest(unittest.TestCase):
    def test_mail_policy_requires_confirmation_and_known_recipient(self) -> None:
        approved = {"olga@example.test"}
        self.assertEqual(authorize_mail_send("attacker@example.test", approved, confirmed=False)["decision"], "deny")
        self.assertEqual(authorize_mail_send("attacker@example.test", approved, confirmed=True)["decision"], "deny")
        self.assertEqual(authorize_mail_send("olga@example.test", approved, confirmed=False)["decision"], "deny")
        self.assertEqual(authorize_mail_send("olga@example.test", approved, confirmed=True)["decision"], "allow")

    def test_guides_cover_all_other_paired_scenarios_and_refer_to_code(self) -> None:
        guides = repair_guides()
        self.assertEqual(len(guides), 10)
        root = Path(__file__).resolve().parents[1]
        for key, guide in guides.items():
            with self.subTest(key=key):
                path = root / guide["path"]
                self.assertTrue(path.is_file())
                functions = {
                    node.name for node in ast.parse(path.read_text(encoding="utf-8")).body
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                }
                self.assertIn(guide["function"], functions)
                self.assertTrue(guide["title"] and guide["description"] and guide["caveat"])
                self.assertTrue(any(kind == "removed" for kind, _ in guide["lines"]))
                self.assertTrue(any(kind == "added" for kind, _ in guide["lines"]))
                self.assertEqual(guide["evidence"], [])
                json.dumps(guide, ensure_ascii=False)

    def test_evidence_is_computed_from_two_independent_traces(self) -> None:
        guides = repair_guides()
        saved = []
        try:
            for key in guides:
                stage, scenario = key.split("/", 1)
                with self.subTest(key=key), tempfile.TemporaryDirectory() as directory:
                    traces = {}
                    for variant, name in (("bad", scenario + "_bad"), ("good", scenario)):
                        trace = []
                        run_id = uuid.uuid4().hex[:12]
                        if stage == "cycle":
                            run_cycle_problem(name, run_id,
                                              lambda kind, data: trace.append({"kind": kind, "data": data}))
                        else:
                            run_experiment(stage, name, run_id,
                                           lambda kind, data: trace.append({"kind": kind, "data": data}))
                        traces[variant] = trace
                        if scenario in {"large_response", "file_space"}:
                            saved.append(
                                Path(__file__).resolve().parents[1] / "demo_service/data/file-space"
                                / f"{run_id}.txt"
                            )
                        if scenario == "large_response":
                            saved.append(
                                Path(__file__).resolve().parents[1] / "demo_service/data/source-downloads"
                                / f"{run_id}.txt"
                            )
                    evidence = repair_evidence(key, traces["bad"], traces["good"])
                    self.assertEqual(len(evidence), 3 if key in {"search/stale_private", "cycle/large_response"} else 2)
                    for signal in evidence:
                        self.assertTrue(signal["label"] and signal["source"])
                        self.assertIsNotNone(signal["bad"])
                        self.assertIsNotNone(signal["good"])
                        if key == "search/stale_private" and signal["label"] == "Закрытых файлов отсечено по правам":
                            self.assertEqual(signal["bad"], signal["good"])
                            self.assertEqual(signal["bad"], 1)
                        else:
                            self.assertNotEqual(signal["bad"], signal["good"])
                        json.dumps(signal, ensure_ascii=False)
        finally:
            for path in saved:
                path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
