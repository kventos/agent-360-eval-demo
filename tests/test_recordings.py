"""Recorded demo runs remain portable and are never mistaken for live calls."""

import tempfile
import unittest
from pathlib import Path

from demo_service.architecture import SCENARIO_PROMPTS
from demo_service.recordings import (
    get_recorded_report, get_recorded_run, load_bundle, recorded_file_bytes,
    recording_catalog, save_bundle, split_bundle,
)


def _run(stage: str, scenario: str, run_id: str) -> dict:
    return {
        "id": run_id, "stage": stage, "scenario": scenario,
        "provider": "cloud", "status": "completed", "execution": "model_experiment",
        "trace": [{"kind": "cycle", "data": {
            "iteration": 1, "title": "Шаг", "model_exchange": {
                "mode": "actual", "input": "Запрос", "output": "Ответ модели",
                "response_id": "resp-test-1",
            },
        }}],
    }


def _bundle() -> dict:
    return {
        "format_version": 1,
        "recorded_at": "2026-12-02T13:00:00+03:00",
        "model": "gpt-test",
        "pairs": {"search/semantic_paraphrase": {
            "bad": _run("search", "semantic_paraphrase_bad", "aabbccddeeff"),
            "good": _run("search", "semantic_paraphrase", "001122334455"),
        }},
        "singletons": {"cycle/kometa": _run("cycle", "kometa", "112233445566")},
        "reports": {"eval_basket": {"passed": 12, "total": 12}},
    }


class RecordingsTest(unittest.TestCase):
    def test_checked_in_runs_use_current_demo_queries(self) -> None:
        bundle = load_bundle()
        for key, pair in bundle["pairs"].items():
            for variant, run in pair.items():
                with self.subTest(case=key, variant=variant):
                    self.assertEqual(run["prompt"], SCENARIO_PROMPTS[key])
        for key, run in bundle["singletons"].items():
            with self.subTest(case=key):
                self.assertEqual(run["prompt"], SCENARIO_PROMPTS[key])

    def test_roundtrip_preserves_model_exchange_and_marks_replay(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_bundle(_bundle(), root)
            self.assertEqual(load_bundle(root)["model"], "gpt-test")
            self.assertEqual(recording_catalog(root)["pairs"]["search/semantic_paraphrase"],
                             {"bad": True, "good": True})
            bad = get_recorded_run("search", "semantic_paraphrase", "bad", root)
            good = get_recorded_run("search", "semantic_paraphrase", "good", root)
            self.assertEqual(bad["scenario"], "semantic_paraphrase_bad")
            self.assertEqual(good["scenario"], "semantic_paraphrase")
            self.assertEqual(good["trace"][0]["data"]["model_exchange"]["response_id"], "resp-test-1")
            self.assertTrue(good["replay"]["recorded"])
            self.assertEqual(get_recorded_run("cycle", "kometa", root=root)["id"], "112233445566")
            self.assertEqual(get_recorded_report("eval_basket", root)["passed"], 12)
            self.assertTrue(get_recorded_report("eval_basket", root)["replay"]["recorded"])
            self.assertNotIn("replay", load_bundle(root)["pairs"]["search/semantic_paraphrase"]["good"])

    def test_rejects_mismatched_or_unfinished_runs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            bundle = _bundle()
            bundle["pairs"]["search/semantic_paraphrase"]["bad"]["scenario"] = "wrong"
            with self.assertRaisesRegex(ValueError, "не соответствует"):
                save_bundle(bundle, directory)
            self.assertFalse((Path(directory) / "manifest.json").exists())
            bundle = _bundle()
            bundle["pairs"]["search/semantic_paraphrase"]["good"]["status"] = "failed"
            with self.assertRaisesRegex(ValueError, "не является завершённым"):
                save_bundle(bundle, directory)

    def test_partial_capture_exposes_only_completed_variants(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            bundle = _bundle()
            del bundle["pairs"]["search/semantic_paraphrase"]["good"]
            save_bundle(bundle, directory)
            catalog = recording_catalog(directory)
            self.assertEqual(catalog["pairs"]["search/semantic_paraphrase"],
                             {"bad": True, "good": False})
            self.assertEqual(get_recorded_run("search", "semantic_paraphrase", "bad", directory)["id"],
                             "aabbccddeeff")
            with self.assertRaises(KeyError):
                get_recorded_run("search", "semantic_paraphrase", "good", directory)

    def test_split_bundle_preserves_public_api_and_keeps_index_small(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = _bundle()
            bundle["pairs"]["search/semantic_paraphrase"]["good"]["trace"][0]["data"]["large"] = "x" * 100_000
            manifest = save_bundle(bundle, root)
            monolith_size = manifest.stat().st_size
            catalog = split_bundle(root)
            self.assertEqual(catalog["format_version"], 3)
            self.assertLess(manifest.stat().st_size, monolith_size // 10)
            self.assertEqual(load_bundle(root)["pairs"]["search/semantic_paraphrase"]["good"]["trace"][0]["data"]["large"],
                             "x" * 100_000)
            self.assertEqual(get_recorded_run("search", "semantic_paraphrase", "good", root)["id"],
                             "001122334455")
            self.assertEqual(get_recorded_report("eval_basket", root)["passed"], 12)
            self.assertEqual(split_bundle(root), catalog)
            self.assertTrue((root / "runs" / "search__semantic_paraphrase__good.json.gz").is_file())
            self.assertTrue((root / "reports" / "eval_basket.json.gz").is_file())

    def test_split_bundle_keeps_partial_capture_available(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            bundle = _bundle()
            del bundle["pairs"]["search/semantic_paraphrase"]["good"]
            save_bundle(bundle, directory)
            split_bundle(directory)
            self.assertEqual(recording_catalog(directory)["pairs"]["search/semantic_paraphrase"],
                             {"bad": True, "good": False})
            with self.assertRaises(KeyError):
                get_recorded_run("search", "semantic_paraphrase", "good", directory)

    def test_index_rejects_noncanonical_shard_paths(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_bundle(_bundle(), root)
            split_bundle(root)
            manifest = root / "manifest.json"
            import json
            index = json.loads(manifest.read_text(encoding="utf-8"))
            index["pairs"]["search/semantic_paraphrase"]["bad"] = "../secret.json"
            manifest.write_text(json.dumps(index), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Некорректный путь"):
                get_recorded_run("search", "semantic_paraphrase", "bad", root)

    def test_catalog_marks_missing_shard_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_bundle(_bundle(), root)
            split_bundle(root)
            (root / "runs" / "search__semantic_paraphrase__good.json.gz").unlink()
            self.assertFalse(recording_catalog(root)["pairs"]["search/semantic_paraphrase"]["good"])
            with self.assertRaisesRegex(ValueError, "Не удалось прочитать"):
                get_recorded_run("search", "semantic_paraphrase", "good", root)

    def test_file_lookup_allows_only_recorded_run_ids(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "files").mkdir()
            (root / "files" / "001122334455.txt").write_text("Синтетический файл", encoding="utf-8")
            self.assertEqual(recorded_file_bytes("001122334455", root).decode(), "Синтетический файл")
            with self.assertRaises(ValueError):
                recorded_file_bytes("../../secret", root)
            with self.assertRaises(KeyError):
                recorded_file_bytes("aabbccddeeff", root)

    def test_v2_plain_shards_remain_readable_and_migrate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_bundle(_bundle(), root)
            split_bundle(root)
            import gzip
            import json
            manifest = root / "manifest.json"
            index = json.loads(manifest.read_text(encoding="utf-8"))
            refs = []
            for pair in index["pairs"].values():
                refs.extend(pair.values())
            refs.extend(index["singletons"].values())
            refs.extend(index["reports"].values())
            for ref in refs:
                compressed = root / ref
                plain = compressed.with_suffix("")
                plain.write_bytes(gzip.decompress(compressed.read_bytes()))
                compressed.unlink()
            for pair in index["pairs"].values():
                for variant, ref in pair.items():
                    pair[variant] = ref.removesuffix(".gz")
            for section in ("singletons", "reports"):
                for key, ref in index[section].items():
                    index[section][key] = ref.removesuffix(".gz")
            index["format_version"] = 2
            manifest.write_text(json.dumps(index), encoding="utf-8")
            self.assertEqual(get_recorded_run("cycle", "kometa", root=root)["id"], "112233445566")
            self.assertEqual(split_bundle(root)["format_version"], 3)
            self.assertEqual(get_recorded_report("eval_basket", root)["passed"], 12)

    def test_missing_and_corrupt_manifest_are_distinct(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertFalse(recording_catalog(root)["available"])
            with self.assertRaises(KeyError):
                get_recorded_run("search", "semantic_paraphrase", "good", root)
            (root / "manifest.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_bundle(root)


if __name__ == "__main__":
    unittest.main()
