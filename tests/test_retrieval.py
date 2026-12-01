"""Behavioral checks for the inspectable hybrid search stage."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from demo_service.retrieval import HybridSearch, OpenAIEmbeddingProvider, SearchDocument


NOW = datetime(2026, 11, 29, tzinfo=timezone.utc)


def document(
    id: str,
    title: str,
    text: str,
    *,
    allowed_users: tuple[str, ...] = ("danil",),
    version: str = "v1",
) -> SearchDocument:
    return SearchDocument(
        id=id,
        service="mail",
        title=title,
        text=text,
        updated_at="2026-11-25T12:00:00+03:00",
        version=version,
        allowed_users=allowed_users,
    )


class KnownVectors:
    model = "test-fixture-vectors"

    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self.vectors = vectors
        self.calls: list[list[str]] = []

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [self.vectors[text] for text in texts]


class HybridSearchTest(unittest.TestCase):
    def test_bm25_finds_exact_identifier_while_embeddings_find_paraphrase(self) -> None:
        exact = document("m-code", "Договор KMT-742", "Номер договора для закупки")
        semantic = document("m-move", "Демонстрация", "Показ сдвинули на пятницу")
        unrelated = document("m-other", "Отчёт", "Бюджет отдела")
        query = "Когда показываем прототип клиенту?"
        embedder = KnownVectors({
            exact.embedding_text: [0.0, 1.0],
            semantic.embedding_text: [1.0, 0.0],
            unrelated.embedding_text: [0.0, -1.0],
            query: [1.0, 0.0],
        })
        index = HybridSearch([exact, semantic, unrelated], embedder=embedder)

        exact_result = index.search("KMT-742", user_id="danil", mode="lexical", now=NOW)
        self.assertEqual(exact_result["hits"][0]["id"], exact.id)
        self.assertEqual(exact_result["channels"]["vector"], [])
        self.assertEqual(embedder.calls, [], "BM25 must not call the embedding API")

        lexical_result = index.search(query, user_id="danil", mode="lexical", now=NOW)
        self.assertEqual(lexical_result["hits"], [])
        hybrid_result = index.search(query, user_id="danil", mode="hybrid", now=NOW)
        self.assertEqual(hybrid_result["hits"][0]["id"], semantic.id)
        self.assertEqual(hybrid_result["channels"]["vector"][0]["id"], semantic.id)
        self.assertIsNotNone(hybrid_result["hits"][0]["vector_score"])

    def test_acl_is_applied_before_either_search_channel(self) -> None:
        allowed = document("m-allowed", "KMT-742", "Письмо пользователя")
        denied = document(
            "m-denied", "KMT-742 секрет", "Закрытое письмо", allowed_users=("another_user",)
        )
        embedder = KnownVectors({
            allowed.embedding_text: [1.0, 0.0],
            "KMT-742": [1.0, 0.0],
        })
        response = HybridSearch([allowed, denied], embedder=embedder).search(
            "KMT-742", user_id="danil", mode="hybrid", now=NOW
        )
        self.assertEqual(response["acl_filtered_count"], 1)
        self.assertEqual([hit["id"] for hit in response["hits"]], ["m-allowed"])
        self.assertNotIn("m-denied", str(response))
        self.assertNotIn(denied.embedding_text, embedder.calls[0])

    def test_source_revalidation_removes_stale_index_hit(self) -> None:
        stale = document("m-stale", "KMT-742", "Старая дата", version="v1")
        current = document("m-current", "KMT-742", "Актуальная дата", version="v2")
        result = HybridSearch([stale, current]).search(
            "KMT-742",
            user_id="danil",
            mode="lexical",
            now=NOW,
            verify_source=lambda doc: (False, "stale_version") if doc.id == "m-stale" else True,
        )
        self.assertEqual([hit["id"] for hit in result["hits"]], ["m-current"])
        self.assertEqual(result["rejected"], [{"id": "m-stale", "reason": "stale_version"}])

    def test_upsert_and_delete_update_the_index(self) -> None:
        index = HybridSearch([])
        self.assertEqual(index.search("Новая дата", user_id="danil")["hits"], [])
        index.upsert(document("m-new", "Новая дата", "Встреча завтра"))
        self.assertEqual(index.search("Новая дата", user_id="danil")["hits"][0]["id"], "m-new")
        index.delete("m-new")
        self.assertEqual(index.search("Новая дата", user_id="danil")["hits"], [])
        self.assertEqual(index.revision, 3)


class StubOpenAIEmbeddingProvider(OpenAIEmbeddingProvider):
    fetch_calls = 0

    def _fetch(self, texts: list[str]) -> list[list[float]]:
        self.fetch_calls += 1
        return [[float(len(text)), 1.0] for text in texts]


class EmbeddingCacheTest(unittest.TestCase):
    def test_embedding_cache_survives_new_provider_instance(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cache_path = Path(directory) / "vectors.sqlite3"
            first = StubOpenAIEmbeddingProvider(cache_path, api_key="test-only-placeholder")
            self.assertEqual(first.embed_batch(["Комета", "Комета"]), [[6.0, 1.0], [6.0, 1.0]])
            self.assertEqual(first.fetch_calls, 1)

            second = StubOpenAIEmbeddingProvider(cache_path, api_key="test-only-placeholder")
            self.assertEqual(second.embed_batch(["Комета"]), [[6.0, 1.0]])
            self.assertEqual(second.fetch_calls, 0)


if __name__ == "__main__":
    unittest.main()
