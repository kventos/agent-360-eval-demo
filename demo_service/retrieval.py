"""Inspectable BM25 + embedding search for the synthetic agent demo.

The index is deliberately small, so it scans vectors in memory. The vector
branch uses embeddings from a model, not hashed tokens or hand-written synonym
rules. In a production service these two indexes would live behind the service
boundary and be updated from source events.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import ssl
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Protocol, Sequence

from .credentials import get_openai_api_key


_TOKEN = re.compile(r"[\w]+(?:[-_/][\w]+)*", re.UNICODE)
_IDENTIFIER = re.compile(r"\b[\w]+-\d+\b", re.UNICODE)


def _tokens(text: str) -> list[str]:
    return [match.group().casefold() for match in _TOKEN.finditer(text)]


@dataclass(frozen=True)
class SearchDocument:
    id: str
    service: str
    title: str
    text: str
    updated_at: str
    version: str
    allowed_users: tuple[str, ...]
    deleted: bool = False

    @property
    def embedding_text(self) -> str:
        return f"{self.title}\n{self.text}"


class EmbeddingProvider(Protocol):
    model: str

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]: ...


class EmbeddingError(RuntimeError):
    """The semantic channel could not produce a model embedding."""


class OpenAIEmbeddingProvider:
    """OpenAI embeddings with a local SQLite cache for repeatable demos.

    Cached vectors are keyed by model and SHA-256 of the input text. The API key
    remains in process memory and is never stored with vectors or reported in
    an exception. Only synthetic fixture text should be sent from this demo.
    """

    def __init__(
        self,
        cache_path: str | Path,
        *,
        model: str = "text-embedding-3-small",
        base_url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.model = model
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self._api_key = api_key if api_key is not None else get_openai_api_key()
        if not self._api_key:
            raise EmbeddingError("Для векторного поиска нужен ключ OpenAI API")
        with sqlite3.connect(self.cache_path) as connection:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS embeddings (
                    model TEXT NOT NULL,
                    digest TEXT NOT NULL,
                    vector TEXT NOT NULL,
                    PRIMARY KEY (model, digest)
                )"""
            )

    @staticmethod
    def _digest(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _fetch(self, texts: Sequence[str]) -> list[list[float]]:
        import truststore

        request = urllib.request.Request(
            f"{self.base_url}/embeddings",
            data=json.dumps({
                "model": self.model,
                "input": list(texts),
                "encoding_format": "float",
            }, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(
                request,
                timeout=30,
                context=truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT),
            ) as response:
                payload = json.load(response)
        except urllib.error.HTTPError as error:
            raise EmbeddingError(f"OpenAI embeddings: HTTP {error.code}") from error
        except urllib.error.URLError as error:
            raise EmbeddingError("OpenAI embeddings: ошибка сети") from error

        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, list) or len(data) != len(texts):
            raise EmbeddingError("OpenAI embeddings: неверное число векторов")
        vectors: list[list[float] | None] = [None] * len(texts)
        for item in data:
            if not isinstance(item, dict) or not isinstance(item.get("index"), int):
                raise EmbeddingError("OpenAI embeddings: неверный формат ответа")
            index = item["index"]
            values = item.get("embedding")
            if index < 0 or index >= len(texts) or not isinstance(values, list) or not values:
                raise EmbeddingError("OpenAI embeddings: неверный формат вектора")
            try:
                vector = [float(value) for value in values]
            except (TypeError, ValueError) as error:
                raise EmbeddingError("OpenAI embeddings: неверный формат вектора") from error
            if not all(math.isfinite(value) for value in vector):
                raise EmbeddingError("OpenAI embeddings: некорректный вектор")
            vectors[index] = vector
        if any(vector is None for vector in vectors):
            raise EmbeddingError("OpenAI embeddings: пропущен вектор")
        return [vector for vector in vectors if vector is not None]

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        if any(not text.strip() for text in texts):
            raise ValueError("Пустой текст нельзя превратить в вектор")

        digests = [self._digest(text) for text in texts]
        cached: dict[str, list[float]] = {}
        with sqlite3.connect(self.cache_path) as connection:
            for digest in set(digests):
                row = connection.execute(
                    "SELECT vector FROM embeddings WHERE model=? AND digest=?",
                    (self.model, digest),
                ).fetchone()
                if row is not None:
                    cached[digest] = json.loads(row[0])

        missing: dict[str, str] = {}
        for text, digest in zip(texts, digests, strict=True):
            if digest not in cached:
                missing[digest] = text
        if missing:
            keys = list(missing)
            for start in range(0, len(keys), 128):
                batch_keys = keys[start:start + 128]
                batch_vectors = self._fetch([missing[key] for key in batch_keys])
                with sqlite3.connect(self.cache_path) as connection:
                    connection.executemany(
                        "INSERT OR REPLACE INTO embeddings VALUES (?, ?, ?)",
                        [
                            (self.model, key, json.dumps(vector))
                            for key, vector in zip(batch_keys, batch_vectors, strict=True)
                        ],
                    )
                cached.update(zip(batch_keys, batch_vectors, strict=True))
        return [cached[digest] for digest in digests]


class FastEmbedProvider:
    """Local multilingual sentence embeddings for an offline live demo.

    Model weights must be downloaded once before the presentation. During the
    demo ``local_files_only=True`` prevents a silent network dependency.
    """

    DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        model: str = DEFAULT_MODEL,
        local_files_only: bool = True,
    ) -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as error:
            raise EmbeddingError("Для локального векторного поиска установите fastembed") from error

        self.model = model
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        try:
            self._encoder = TextEmbedding(
                model_name=model,
                cache_dir=str(self.cache_dir),
                local_files_only=local_files_only,
            )
        except (OSError, ValueError) as error:
            raise EmbeddingError(
                "Локальная модель эмбеддингов отсутствует; скачайте её перед эфиром"
            ) from error

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        if any(not text.strip() for text in texts):
            raise ValueError("Пустой текст нельзя превратить в вектор")
        try:
            vectors = [vector.tolist() for vector in self._encoder.embed(list(texts))]
        except Exception as error:
            raise EmbeddingError("Локальная модель не смогла построить вектор") from error
        if len(vectors) != len(texts):
            raise EmbeddingError("Локальная модель вернула неполный набор векторов")
        return vectors


def _bm25_scores(query: str, documents: Sequence[SearchDocument]) -> dict[str, float]:
    terms = _tokens(query)
    if not terms or not documents:
        return {}
    bodies = {doc.id: _tokens(f"{doc.title} {doc.title} {doc.text}") for doc in documents}
    lengths = [len(body) for body in bodies.values()]
    average_length = sum(lengths) / len(lengths) or 1.0
    frequencies = {doc_id: Counter(body) for doc_id, body in bodies.items()}
    document_frequency = Counter(
        token for body in bodies.values() for token in set(body)
    )
    scores: dict[str, float] = {}
    for doc in documents:
        score = 0.0
        for term in set(terms):
            count = frequencies[doc.id][term]
            if not count:
                continue
            frequency = document_frequency[term]
            inverse_frequency = math.log1p(
                (len(documents) - frequency + 0.5) / (frequency + 0.5)
            )
            denominator = count + 1.2 * (1 - 0.75 + 0.75 * len(bodies[doc.id]) / average_length)
            score += inverse_frequency * count * 2.2 / denominator
        if score > 0:
            scores[doc.id] = score
    return scores


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or not left:
        raise EmbeddingError("Векторы поиска имеют разную размерность")
    denominator = math.sqrt(sum(value * value for value in left)) * math.sqrt(
        sum(value * value for value in right)
    )
    return sum(x * y for x, y in zip(left, right, strict=True)) / denominator if denominator else 0.0


def _freshness(value: str, now: datetime) -> float:
    try:
        updated = datetime.fromisoformat(value)
        if updated.tzinfo is None:
            updated = updated.replace(tzinfo=timezone.utc)
        age_days = max(0.0, (now - updated).total_seconds() / 86400)
        return 1 / (1 + age_days / 30)
    except ValueError:
        return 0.0


class HybridSearch:
    """Tiny inspectable index with ACL filtering and source revalidation."""

    def __init__(
        self,
        documents: Iterable[SearchDocument],
        *,
        embedder: EmbeddingProvider | None = None,
    ) -> None:
        self._documents = {doc.id: doc for doc in documents}
        self._vectors: dict[str, tuple[str, list[float]]] = {}
        self.embedder = embedder
        self.revision = 1

    def upsert(self, document: SearchDocument) -> None:
        self._documents[document.id] = document
        self._vectors.pop(document.id, None)
        self.revision += 1

    def delete(self, document_id: str) -> None:
        self._documents.pop(document_id, None)
        self._vectors.pop(document_id, None)
        self.revision += 1

    def _vector_scores(self, query: str, documents: Sequence[SearchDocument]) -> dict[str, float]:
        if self.embedder is None:
            raise EmbeddingError("Для гибридного поиска нужен провайдер эмбеддингов")
        missing = [
            doc for doc in documents
            if doc.id not in self._vectors or self._vectors[doc.id][0] != doc.embedding_text
        ]
        if missing:
            vectors = self.embedder.embed_batch([doc.embedding_text for doc in missing])
            if len(vectors) != len(missing):
                raise EmbeddingError("Провайдер вернул неполный набор векторов")
            self._vectors.update({
                doc.id: (doc.embedding_text, vector)
                for doc, vector in zip(missing, vectors, strict=True)
            })
        query_vector = self.embedder.embed_batch([query])[0]
        return {
            doc.id: _cosine(query_vector, self._vectors[doc.id][1])
            for doc in documents
        }

    def search(
        self,
        query: str,
        *,
        user_id: str,
        mode: str = "lexical",
        limit: int = 5,
        verify_source: Callable[[SearchDocument], bool | tuple[bool, str | None]] | None = None,
        now: datetime | None = None,
    ) -> dict:
        if mode not in {"lexical", "hybrid"}:
            raise ValueError("Режим поиска: lexical или hybrid")
        if not query.strip() or limit < 1:
            raise ValueError("Нужны непустой запрос и положительный limit")
        visible = [
            doc for doc in self._documents.values()
            if not doc.deleted and user_id in doc.allowed_users
        ]
        lexical_scores = _bm25_scores(query, visible)
        vector_scores = self._vector_scores(query, visible) if mode == "hybrid" and visible else {}
        lexical_order = sorted(lexical_scores, key=lambda key: (-lexical_scores[key], key))
        vector_order = sorted(vector_scores, key=lambda key: (-vector_scores[key], key))
        lexical_rank = {doc_id: rank for rank, doc_id in enumerate(lexical_order, start=1)}
        vector_rank = {doc_id: rank for rank, doc_id in enumerate(vector_order, start=1)}
        candidate_ids = set(lexical_order[:limit * 3])
        if mode == "hybrid":
            candidate_ids.update(vector_order[:limit * 3])
        identifiers = {match.group().casefold() for match in _IDENTIFIER.finditer(query)}
        query_terms = set(_tokens(query))
        now = now or datetime.now(timezone.utc)
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)

        candidates: list[dict] = []
        for doc_id in candidate_ids:
            doc = self._documents[doc_id]
            bm25 = lexical_scores.get(doc_id, 0.0)
            vector = vector_scores.get(doc_id)
            if mode == "lexical":
                fusion = bm25
            else:
                fusion = 0.0
                if doc_id in lexical_rank:
                    fusion += 60 / (60 + lexical_rank[doc_id])
                if doc_id in vector_rank:
                    fusion += 60 / (60 + vector_rank[doc_id])
            doc_text = doc.embedding_text.casefold()
            exact_identifier = float(bool(identifiers and any(term in doc_text for term in identifiers)))
            title_terms = set(_tokens(doc.title))
            title_overlap = len(query_terms & title_terms) / len(query_terms) if query_terms else 0.0
            freshness = _freshness(doc.updated_at, now)
            rerank = fusion + 0.18 * exact_identifier + 0.06 * title_overlap + 0.02 * freshness
            candidates.append({
                "id": doc.id,
                "service": doc.service,
                "title": doc.title,
                "snippet": doc.text[:180],
                "updated_at": doc.updated_at,
                "version": doc.version,
                "bm25_score": round(bm25, 5),
                "vector_score": round(vector, 5) if vector is not None else None,
                "bm25_rank": lexical_rank.get(doc_id),
                "vector_rank": vector_rank.get(doc_id),
                "fusion_score": round(fusion, 5),
                "rerank_score": round(rerank, 5),
                "rerank_features": {
                    "exact_identifier": exact_identifier,
                    "title_overlap": round(title_overlap, 5),
                    "freshness": round(freshness, 5),
                },
            })
        candidates.sort(key=lambda item: (-item["rerank_score"], item["id"]))

        hits: list[dict] = []
        rejected: list[dict] = []
        for candidate in candidates:
            doc = self._documents[candidate["id"]]
            if verify_source is not None:
                verdict = verify_source(doc)
                accepted, reason = verdict if isinstance(verdict, tuple) else (bool(verdict), None)
                if not accepted:
                    rejected.append({"id": doc.id, "reason": reason or "source_rejected"})
                    continue
            if len(hits) < limit:
                hits.append(candidate)

        return {
            "query": query,
            "mode": mode,
            "index_revision": self.revision,
            "visible_document_count": len(visible),
            "acl_filtered_count": len(self._documents) - len(visible),
            "channels": {
                "bm25": [
                    {"id": doc_id, "score": round(lexical_scores[doc_id], 5)}
                    for doc_id in lexical_order[:limit * 3]
                ],
                "vector": [
                    {"id": doc_id, "score": round(vector_scores[doc_id], 5)}
                    for doc_id in vector_order[:limit * 3]
                ],
            },
            "candidates": candidates,
            "rejected": rejected,
            "hits": hits,
        }
