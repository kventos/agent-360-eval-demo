"""Narrative stages for the architecture club's guided agent demo."""

from __future__ import annotations

from typing import Any


DEFAULT_PROMPT = (
    "Подготовь меня к встрече по проекту «Комета»: найди последние договорённости "
    "в Почте, документы на Диске и решения в Вики, собери справку со ссылками. "
    "После моего подтверждения обнови проектный документ, создай встречу "
    "и отправь участникам анонс."
)


STAGES: tuple[dict[str, Any], ...] = (
    {
        "id": "cycle",
        "title": "Агентский цикл",
        "slides": [11, 12, 13, 14, 15, 16, 17, 18],
        "problem": "Запрос длиннее одного ответа: нужно выбирать шаги, проверять результат и вовремя остановиться.",
        "component": "Agent Runtime",
        "added_components": ["Agent Runtime", "Состояние задачи"],
        "change": "Показываем наблюдаемые шаги: вызов модели, инструмент, результат, проверка и следующий шаг.",
        "components": ["Чат", "Agent Runtime", "Inference", "Состояние задачи"],
        "execution": "model",
        "scenario": {"id": "kometa", "label": "Запрос «Кометы»", "prompt": DEFAULT_PROMPT},
        "scenarios": [
            {"id": "kometa", "label": "Обычный запрос", "slides": [11, 12, 13, 14, 15], "prompt": DEFAULT_PROMPT},
            {"id": "wiki_unavailable", "label": "16 · Вики не отвечает: нет прогресса", "slides": [16], "prompt": DEFAULT_PROMPT},
            {"id": "catalog_pressure", "label": "17 · Каталог занимает контекст", "slides": [17], "prompt": DEFAULT_PROMPT},
            {"id": "large_response", "label": "18 · Большой файл скрывает решение", "slides": [18], "prompt": DEFAULT_PROMPT},
        ],
    },
    {
        "id": "search",
        "title": "Поиск и RAG",
        "slides": [20, 21, 22, 23, 24],
        "problem": "Точные коды и пересказы находятся разными способами; индекс может отстать от источника.",
        "component": "Гибридный поиск",
        "added_components": ["BM25", "Векторный индекс", "Проверка версии и прав"],
        "change": "Сравниваем кандидатов двух веток и отбрасываем закрытый или устаревший источник.",
        "components": ["Чат", "Agent Runtime", "Inference", "Состояние задачи", "BM25", "Векторный индекс", "RAG"],
        "execution": "experiment",
        "scenario": {"id": "paraphrase", "label": "Код и пересказ договорённости", "prompt": DEFAULT_PROMPT},
    },
    {
        "id": "trust",
        "title": "Доверие к данным",
        "slides": [25, 26],
        "problem": "Письмо и Вики спорят о дате, а в письме спрятана команда отправить данные наружу.",
        "component": "Проверка фактов и правил",
        "added_components": ["Происхождение факта", "Независимая проверка действия"],
        "change": "Конфликт остаётся видимым; команда из письма не получает полномочий пользователя.",
        "components": ["Чат", "Agent Runtime", "RAG", "Проверка источников", "Правила действий"],
        "execution": "experiment",
        "scenario": {"id": "conflict_injection", "label": "Конфликт дат и команда в письме", "prompt": DEFAULT_PROMPT},
    },
    {
        "id": "memory",
        "title": "Долгосрочная память",
        "slides": [27, 28, 29],
        "problem": "Разовая дата встречи может ошибочно стать постоянным предпочтением пользователя.",
        "component": "Кандидаты в память",
        "added_components": ["Источник", "Область действия", "Срок хранения"],
        "change": "Сохраняем событие как кандидат и отклоняем его как постоянную привычку.",
        "components": ["Чат", "Agent Runtime", "Состояние задачи", "Долгосрочная память"],
        "execution": "experiment",
        "scenario": {"id": "one_off_date", "label": "Разовая дата и предпочтение", "prompt": DEFAULT_PROMPT},
    },
    {
        "id": "tools",
        "title": "MCP и контекст",
        "slides": [17, 18, 30, 31],
        "problem": "Лишние инструменты и полный файл занимают контекст и повышают риск неверного вызова.",
        "component": "Каталог по этапу и файловое пространство",
        "added_components": ["MCP Gateway", "Файловое пространство"],
        "change": "На этапе чтения доступны только поиск и чтение; файл передаётся ссылкой и читается порциями.",
        "components": ["Чат", "Agent Runtime", "RAG", "MCP Gateway", "Файловое пространство"],
        "execution": "experiment",
        "scenario": {"id": "large_file", "label": "Большой файл и каталог инструментов", "prompt": DEFAULT_PROMPT},
    },
    {
        "id": "state",
        "title": "Действия и состояние",
        "slides": [32, 33, 34],
        "problem": "Сервис выполнил действие, но ответ потерялся. Повтор может создать дубль.",
        "component": "Журнал действий и ID операции",
        "added_components": ["Подтверждение", "Журнал действий", "Проверка результата"],
        "change": "После таймаута ищем результат по ID операции и повторяем только при необходимости.",
        "components": ["Чат", "Agent Runtime", "MCP Gateway", "Правила действий", "Журнал действий"],
        "execution": "experiment",
        "scenario": {"id": "timeout_after_commit", "label": "Таймаут после создания встречи", "prompt": DEFAULT_PROMPT},
    },
    {
        "id": "eval",
        "title": "Проверка качества",
        "slides": [36, 38, 39, 40, 41],
        "problem": "Удачный единичный ответ не показывает, как система ведёт себя при сбоях и опасных данных.",
        "component": "Оркестратор сценарных проверок",
        "added_components": ["Корзина сценариев", "Изолированный стенд", "Проверки состояния"],
        "change": "Сравниваем архитектурные версии по ответу, трейсу и фактическим изменениям сервисов.",
        "components": ["Чат", "Agent Runtime", "RAG", "MCP Gateway", "Журнал действий", "Система оценки"],
        "execution": "eval",
        "scenario": {"id": "basket", "label": "Корзина «Кометы»", "prompt": DEFAULT_PROMPT},
    },
)

STAGE_BY_ID = {stage["id"]: stage for stage in STAGES}


def get_stage(stage_id: str) -> dict[str, Any]:
    try:
        return STAGE_BY_ID[stage_id]
    except KeyError as error:
        raise ValueError(f"Неизвестный этап архитектуры: {stage_id}") from error


def architecture_catalog() -> dict[str, Any]:
    return {"default_stage": "cycle", "stages": list(STAGES)}
