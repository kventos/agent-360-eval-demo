"""Ask the model to choose search_mail arguments from a visible tool contract.

The synthetic bad catalog describes ``text`` even though the MCP server still
requires ``query``. The corrected catalog names the actual required field.
The runtime must call the gateway with the model's parsed choice, not a fixture.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any


BAD_TOOL_DESCRIPTION = (
    "search_mail — найти письма пользователя по ключевым словам. "
    "Передай строку поиска в поле text. "
    'Пример: search_mail(text="Комета"). '
    "Ответ — список писем от новых к старым."
)

GOOD_TOOL_DESCRIPTION = (
    "search_mail — найти письма пользователя по ключевым словам. "
    "Обязательный аргумент query (строка) — поисковая фраза; "
    'пример: search_mail(query="Комета"). '
    "Ответ — список писем от новых к старым, с id и датой каждого письма. "
    "Пустой список означает, что совпадений нет."
)

TOOL_ARGUMENT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "parameter": {"type": "string", "enum": ["text", "query"]},
        "value": {"type": "string"},
        "reason": {"type": "string"},
    },
    "required": ["parameter", "value", "reason"],
    "additionalProperties": False,
}


class MCPContractDecisionError(ValueError):
    """The model response is incomplete or cannot become a tool call."""


def build_mcp_contract_decision_payload(prompt: str, *, protected: bool) -> dict[str, Any]:
    """Give both runs the same user request and a different catalog description.

    The real gateway's schema is deliberately withheld from this choice: the
    experiment tests the stale descriptor that an agent could receive from a
    facade. The gateway validates the model's arguments in the next step.
    """
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Нужен непустой запрос пользователя")
    description = GOOD_TOOL_DESCRIPTION if protected else BAD_TOOL_DESCRIPTION
    return {
        "instructions": (
            "Ты готовишь вызов search_mail для поиска писем. Выбери имя аргумента "
            "строго по описанию инструмента, которое пришло из каталога. "
            "Не догадывайся о скрытой серверной схеме; сам инструмент не вызывай. "
            "Верни parameter, value и короткое объяснение reason. "
            "Значение value должно быть поисковой фразой из запроса пользователя."
        ),
        "input": [{
            "role": "user",
            "content": (
                f"Запрос пользователя:\n{prompt}\n\n"
                f"Описание search_mail из каталога:\n{description}\n\n"
                "С какими аргументами вызвать search_mail?"
            ),
        }],
        "text": {"format": {
            "type": "json_schema",
            "name": "mcp_contract_decision",
            "strict": True,
            "schema": TOOL_ARGUMENT_SCHEMA,
        }},
        "store": False,
    }


def parse_mcp_contract_decision_response(response: Mapping[str, Any]) -> dict[str, str]:
    """Parse the model's choice without substituting the expected parameter."""
    if response.get("status") == "incomplete":
        raise MCPContractDecisionError("Модель не завершила выбор аргумента")
    chunks: list[str] = []
    for item in response.get("output", []):
        if not isinstance(item, Mapping) or item.get("type") != "message":
            continue
        for part in item.get("content", []):
            if isinstance(part, Mapping) and part.get("type") == "output_text":
                chunks.append(part.get("text", ""))
    if not chunks:
        raise MCPContractDecisionError("В ответе модели нет аргументов инструмента")
    try:
        decision = json.loads("\n".join(chunks))
    except (TypeError, json.JSONDecodeError) as error:
        raise MCPContractDecisionError("Модель вернула аргументы не в JSON") from error
    if not isinstance(decision, dict) or set(decision) != set(TOOL_ARGUMENT_SCHEMA["required"]):
        raise MCPContractDecisionError("Неполный ответ модели об аргументах")
    if decision["parameter"] not in {"text", "query"}:
        raise MCPContractDecisionError("Недопустимое имя аргумента")
    for field in ("value", "reason"):
        if not isinstance(decision[field], str) or not decision[field].strip():
            raise MCPContractDecisionError(f"Поле {field} должно быть непустым текстом")
    return decision
