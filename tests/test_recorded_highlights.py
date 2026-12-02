"""The colored phrases in the demo must come from recorded model responses."""

import re
import unittest

from demo_service.architecture import MODEL_HIGHLIGHTS, architecture_catalog
from demo_service.recordings import load_bundle


class RecordedHighlightsTests(unittest.TestCase):
    def test_every_pair_highlights_words_the_model_actually_returned(self) -> None:
        pairs = load_bundle()["pairs"]
        self.assertEqual(set(MODEL_HIGHLIGHTS), set(pairs))
        self.assertEqual(architecture_catalog()["model_highlights"], MODEL_HIGHLIGHTS)

        for key, pair in pairs.items():
            self.assertEqual(set(MODEL_HIGHLIGHTS[key]), {"bad", "good"})
            for variant, run in pair.items():
                with self.subTest(case=key, variant=variant):
                    spec = MODEL_HIGHLIGHTS[key][variant]
                    self.assertIn(spec["tone"], {"risk", "safe"})
                    self.assertEqual(spec["tone"], "risk" if variant == "bad" else "safe")
                    self.assertTrue(spec["meaning"].strip())
                    pattern = re.compile(spec["pattern"], re.IGNORECASE)
                    steps = [
                        exchange
                        for event in run["trace"]
                        if (exchange := event.get("data", {}).get("model_exchange", {})).get("mode") == "actual"
                        and exchange.get("output")
                    ]
                    outputs = [exchange["output"] for exchange in steps]
                    self.assertTrue(outputs, "Нет сохранённого ответа модели")
                    all_steps = [
                        event for event in run["trace"]
                        if event["kind"] == ("cycle_step" if run["stage"] == "cycle" else "cycle")
                        and isinstance(event.get("data", {}).get("iteration"), int)
                        and event.get("data", {}).get("title")
                    ]
                    focus = spec["focus_step"] - 1
                    self.assertGreaterEqual(focus, 0)
                    self.assertLess(focus, len(all_steps))
                    focused_exchange = all_steps[focus]["data"].get("model_exchange", {})
                    self.assertEqual(focused_exchange.get("mode"), "actual")
                    self.assertRegex(focused_exchange["output"], pattern)
                    matches = [
                        (output, match)
                        for output in outputs
                        for match in pattern.finditer(output)
                        if match.group(0).strip()
                    ]
                    self.assertTrue(matches, "Подсветка не найдёт ни одного слова в сохранённых ответах")
                    for output, match in matches:
                        self.assertEqual(match.group(0), output[match.start():match.end()])


if __name__ == "__main__":
    unittest.main()
