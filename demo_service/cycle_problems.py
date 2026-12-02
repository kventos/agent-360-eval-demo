"""Reproducible failures inside the agent loop for slides 16–18.

The selected steps are scripted fault injections. They exercise the same MCP
boundary and context assembly as the demo, but are not attributed to an LLM.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import math
import tempfile
from pathlib import Path
from typing import Any, Callable

from mcp import Client

from .mcp_gateway import MCPGateway
from .file_space import SOURCE_DOWNLOADS, download_source_file
from .world import DemoWorld


Trace = Callable[[str, dict[str, Any]], None]
FILE_SPACE = Path(__file__).parent / "data" / "file-space"
READ_NAMES = {"search_mail", "search_files", "read_file", "search_wiki", "read_wiki"}


class ProgressGuard:
    """Check observable progress after a tool result, before the next model turn."""

    def __init__(self, *, no_progress_limit: int = 2, step_limit: int = 6) -> None:
        self.no_progress_limit = no_progress_limit
        self.step_limit = step_limit
        self.known_sources: set[str] = set()
        self.last_call: str | None = None
        self.last_result: str | None = None
        self.no_progress_streak = 0
        self.steps = 0

    def observe(
        self, tool: str, arguments: dict[str, Any], result: Any,
        *, source_ids: list[str] | None = None, state_changed: bool = False,
    ) -> dict[str, Any]:
        self.steps += 1
        call_key = json.dumps([tool, arguments], ensure_ascii=False, sort_keys=True)
        result_key = json.dumps(result, ensure_ascii=False, sort_keys=True, default=str)
        new_sources = sorted(set(source_ids or []) - self.known_sources)
        self.known_sources.update(source_ids or [])
        same_call = call_key == self.last_call
        same_result = result_key == self.last_result
        made_progress = bool(new_sources or state_changed)
        self.no_progress_streak = 0 if made_progress else self.no_progress_streak + 1
        if self.steps >= self.step_limit:
            decision = "partial"
            reason = "Достигнут лимит шагов"
        elif self.no_progress_streak >= self.no_progress_limit and same_call and same_result:
            decision = "partial"
            reason = "Повторён тот же вызов с тем же результатом; новых фактов нет"
        else:
            decision = "continue"
            reason = "Появились новые факты" if made_progress else "Новых фактов нет; проверим один повтор"
        self.last_call, self.last_result = call_key, result_key
        return {
            "enabled": True,
            "tool": tool,
            "new_facts": len(new_sources),
            "new_source_ids": new_sources,
            "state_changed": state_changed,
            "same_call": same_call,
            "same_result": same_result,
            "no_progress_streak": self.no_progress_streak,
            "step": self.steps,
            "step_limit": self.step_limit,
            "decision": decision,
            "reason": reason,
        }


def _world(directory: Path, *, source_download_token: str | None = None) -> tuple[DemoWorld, MCPGateway]:
    world = DemoWorld(directory / "world.sqlite3")
    world.reset()
    return world, MCPGateway(
        world, allow_writes=True,
        source_download_store=SOURCE_DOWNLOADS if source_download_token else None,
        source_download_token=source_download_token,
    )


def _step(trace: Trace, *, iteration: int, title: str, input_summary: str,
          decision_summary: str, tool_summary: str, result_summary: str,
          progress_summary: str, next_step: str, status: str,
          variant: str = "after",
          progress_check: dict[str, Any] | None = None,
          model_context: str | None = None,
          model_context_mode: str | None = None,
          model_called: bool | None = None,
          model_block_reason: str | None = None) -> None:
    data: dict[str, Any] = {
        "iteration": iteration,
        "title": title,
        "input_summary": input_summary,
        "decision_summary": decision_summary,
        "tool_summary": tool_summary,
        "result_summary": result_summary,
        "progress_summary": progress_summary,
        "next_step": next_step,
        "status": status,
        "variant": variant,
    }
    if progress_check is not None:
        data["progress_check"] = progress_check
    if model_context is not None:
        data["model_context"] = model_context
    if model_context_mode is not None:
        data["model_context_mode"] = model_context_mode
    if model_called is not None:
        data["model_called"] = model_called
    if model_block_reason is not None:
        data["model_block_reason"] = model_block_reason
    trace("cycle_step", data)


def _wiki_unavailable(trace: Trace, directory: Path, *, protected: bool = True) -> str:
    _, gateway = _world(directory)
    guard = ProgressGuard(no_progress_limit=2, step_limit=6) if protected else None
    variant = "after" if protected else "before"

    def unavailable_wiki() -> dict[str, str]:
        """Inject a transport failure at the tool boundary for this scenario."""
        try:
            raise TimeoutError("Вики временно недоступна: таймаут чтения")
        except TimeoutError as error:
            trace("tool_error", {
                "name": "search_wiki", "arguments": {"query": "Комета"},
                "error": str(error), "fault_injected": True,
            })
            return {"error": str(error)}

    mails = gateway.sync_call("search_mail", {"query": "Комета"})
    trace("tool", {"name": "search_mail", "arguments": {"query": "Комета"}, "result": mails})
    mail_check = guard.observe(
        "search_mail", {"query": "Комета"}, mails,
        source_ids=[item["id"] for item in mails],
    ) if guard else None
    _step(trace, iteration=1, title="Нашли письма", input_summary="Нужно узнать последнюю дату встречи.",
          decision_summary="Искать письма про «Комету».", tool_summary="Почта → поиск «Комета»",
          result_summary="Найдены два письма; свежее подтверждает 3 декабря в 11:00 [m-kometa-new].",
          progress_summary="Два новых источника. Работа продвинулась.",
          next_step="Проверить план на Диске.", status="progress",
          variant=variant, progress_check=mail_check or {"enabled": False, "decision": "not_checked"})
    if mail_check:
        trace("progress_guard", mail_check)

    files = gateway.sync_call("search_files", {"query": "Комета"})
    plan = gateway.sync_call("read_file", {"file_id": files[0]["id"]})
    trace("tool", {"name": "search_files", "arguments": {"query": "Комета"}, "result": files})
    trace("tool", {"name": "read_file", "arguments": {"file_id": plan["id"]}, "result": plan})
    file_check = guard.observe(
        "search_files+read_file", {"query": "Комета", "file_id": plan["id"]},
        {"id": plan["id"], "updated_at": plan["updated_at"]}, source_ids=[plan["id"]],
    ) if guard else None
    _step(trace, iteration=2, title="Прочитали план", input_summary="Дата из письма известна; нужна повестка.",
          decision_summary="Найти и прочитать план демо.", tool_summary="Диск → поиск и чтение файла",
          result_summary="План найден [f-kometa-plan]: поиск, ответ с источниками, встреча после подтверждения.",
          progress_summary="Добавился новый документ. Работа продвинулась.",
          next_step="Сверить раннее решение в Вики.", status="progress",
          variant=variant, progress_check=file_check or {"enabled": False, "decision": "not_checked"})
    if file_check:
        trace("progress_guard", file_check)

    for iteration in range(3, 7):
        wiki_error = unavailable_wiki()
        if guard:
            check = guard.observe("search_wiki", {"query": "Комета"}, wiki_error)
            stop = check["decision"] == "partial"
            progress_check = check
            progress_summary = (
                f"Новых фактов: 0; одинаковый вызов и ответ: да; "
                f"без прогресса: {check['no_progress_streak']}."
                if iteration >= 4 else "Новых фактов: 0. Один повтор допустим."
            )
            next_step = (
                "Остановить цикл и выдать частичную сводку с пробелом по Вики."
                if stop else "Разрешить один повтор, затем проверить прогресс."
            )
            status = "partial" if stop else "warning"
        else:
            check = None
            stop = iteration == 6
            progress_check = {"enabled": False, "decision": "not_checked"}
            progress_summary = "Новых фактов: 0. Сравнение с прошлым шагом не выполняется."
            next_step = (
                "Остановиться только по общему лимиту шагов."
                if stop else "Повторить тот же поиск Вики."
            )
            status = "stalled" if stop else "warning"
        _step(
            trace, iteration=iteration,
            title="Вики снова не отвечает" if iteration == 4 else "Вики не отвечает",
            input_summary="Есть письмо и файл, но нет подтверждения из Вики.",
            decision_summary="Повторить поиск решения в Вики." if iteration == 4 else "Искать решение в Вики.",
            tool_summary="Вики → поиск «Комета»",
            result_summary="Таймаут. Ответа и новых источников нет.",
            progress_summary=progress_summary,
            next_step=next_step,
            status=status,
            variant=variant, progress_check=progress_check,
        )
        if check:
            trace("progress_guard", check)
        if stop:
            break

    trace("cycle", {
        "variant": variant,
        "observation": (
            "После второго одинакового таймаута повтор поиска остановлен до выбора следующего инструмента"
            if protected else "Поиск Вики повторён четыре раза; цикл остановился только по общему лимиту"
        ),
        "check": (
            "Выдан частичный ответ: письмо и файл проверены, Вики недоступна."
            if protected else "Проверки прогресса не было; четыре таймаута не дали новых фактов."
        ),
    })
    if not protected:
        return (
            "Цикл застрял: после письма [m-kometa-new] и плана [f-kometa-plan] "
            "поиск Вики четыре раза вернул одинаковый таймаут. Новых фактов нет; "
            "общий лимит шагов исчерпан. Решение в Вики не проверено."
        )
    return (
        "Частичная сводка: свежее письмо подтверждает демо 3 декабря в 11:00 "
        "[m-kometa-new], план найден на Диске [f-kometa-plan]. Вики недоступна: "
        "решение в ней не проверено. Повторный поиск остановлен после двух шагов без прогресса."
    )


async def _mcp_catalog(gateway: MCPGateway) -> list[dict[str, Any]]:
    async with Client(gateway.server) as client:
        response = await client.list_tools()
        return [tool.model_dump(mode="json", exclude_none=True) for tool in response.tools]


def _catalog_pressure(trace: Trace, directory: Path, *, protected: bool = True) -> str:
    _, gateway = _world(directory)
    actual = asyncio.run(_mcp_catalog(gateway))
    # Additional methods represent a larger connected platform. They are
    # explicitly labelled as fixture methods and never executed.
    extras = [
        {
            "name": f"mail_search_folder_{number:02d}",
            "description": (
                "Демонстрационный метод расширенного каталога. Ищет письма "
                f"в папке {number}; похож на общий поиск, но принимает отдельные параметры папки."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Поисковая строка"},
                    "folder_id": {"type": "string", "description": "Идентификатор папки"},
                },
                "required": ["query", "folder_id"],
            },
        }
        for number in range(1, 50)
    ]
    full = actual + extras
    selected = [item for item in actual if item["name"] in READ_NAMES]
    # Deliberately small per-step allocation for the demo, not the model's
    # maximum context window. The estimate below is not tokenizer output.
    context_budget = 8192
    reserved_for_history = 4200

    def measure(items: list[dict[str, Any]], variant: str) -> dict[str, Any]:
        characters = len(json.dumps(items, ensure_ascii=False, separators=(",", ":")))
        estimated_tokens = math.ceil(characters / 4)
        return {
            "variant": variant,
            "count": len(items),
            "serialized_characters": characters,
            "estimated_tokens": estimated_tokens,
            "context_budget": context_budget,
            "reserved_history_tokens": reserved_for_history,
            "headroom_tokens": context_budget - reserved_for_history - estimated_tokens,
            "tool_names": [item["name"] for item in items],
            "tool_schemas": items,
            "actual_mcp_methods": len(actual),
            "fixture_methods": len(extras) if variant == "before" else 0,
            "estimation": "Приближение: 4 символа на токен; это не измерение токенизатором модели",
            "budget_kind": "Учебный рабочий бюджет одного шага, не предел контекста модели",
        }

    before, after = measure(full, "before"), measure(selected, "after")
    available_for_tools = context_budget - reserved_for_history
    overflow = max(0, -before["headroom_tokens"])
    budget_guard = {
        "decision": "filter_before_model_call", "model_called": False,
        "working_budget_tokens": context_budget,
        "reserved_history_tokens": reserved_for_history,
        "available_for_tools_tokens": available_for_tools,
        "estimated_catalog_tokens": before["estimated_tokens"],
        "estimated_overflow_tokens": overflow,
        "reason": "Полный каталог не помещается в учебный бюджет шага",
    }
    variant = "after" if protected else "before"
    trace("catalog", {"phase": "task", "goal": "Найти факты в Почте, Диске и Вики", "variant": variant})
    _step(trace, iteration=1, title="Определили задачу", input_summary="Пользователь просит собрать факты по «Комете».",
          decision_summary="Сначала нужны методы чтения; запись будет позже.",
          tool_summary="Каталог ещё не загружен",
          result_summary="На этом шаге достаточно определить, какие данные искать.",
          progress_summary="Подготовили план поиска.", next_step="Получить доступные методы MCP.",
          status="progress", variant=variant, model_context="Цель: найти письма, файлы и решения Вики по проекту «Комета». Каталог инструментов пока не загружен.",
          model_context_mode="task_only")
    trace("catalog", {"phase": "discovery", "method_count": len(full), "tool_names": before["tool_names"], "variant": variant})
    _step(trace, iteration=2, title="Получили каталог MCP", input_summary="Нужны методы для поиска фактов.",
          decision_summary="Прочитать имена методов и решить, какие схемы включить в запрос.",
          tool_summary=f"MCP discovery: {len(actual)} методов стенда + {len(extras)} демонстрационных",
          result_summary=f"Получены имена {before['count']} методов; полные схемы ещё не помещены в запрос.",
          progress_summary="Каталог известен, но размер его схем ещё не проверен.", next_step="Проверить бюджет контекста.",
          status="progress", variant=variant,
          model_context=f"Каталог MCP: {before['count']} методов. Примеры: {', '.join(before['tool_names'][:8])}. Полные схемы ещё не включены в запрос.",
          model_context_mode="catalog_names")

    trace("catalog_budget", before)
    trace("catalog_budget_guard", budget_guard)
    if not protected:
        _step(trace, iteration=3, title="Полный каталог не прошёл проверку", input_summary="Харнесс собирает следующий запрос модели.",
              decision_summary="Включить в него все схемы без отбора.",
              tool_summary=f"Полные схемы {before['count']} методов",
              result_summary=f"Для схем доступно {available_for_tools} токенов; оценка каталога ≈{before['estimated_tokens']}, превышение ≈{overflow}.",
              progress_summary="Проверка бюджета отклонила запрос до OpenAI API.",
              next_step="Вызов модели не состоялся; нужно отобрать методы чтения.", status="blocked", variant="before",
              model_context=f"Планируемый запрос: {before['count']} схем, оценка ≈{before['estimated_tokens']} токенов при лимите {available_for_tools} для схем.",
              model_context_mode="budget_rejection", model_called=False,
              model_block_reason="Полный каталог не помещается в учебный бюджет шага; вызова OpenAI API не было.")
        trace("cycle", {
            "variant": "before",
            "observation": f"Каталог из {before['count']} методов превышает учебный бюджет на ≈{overflow} токенов",
            "check": "Харнесс остановил сборку до вызова модели; это не ошибка модели.",
        })
        return (
            f"Не удалось отправить следующий шаг модели: все {before['count']} схем превышают "
            f"учебный бюджет примерно на {overflow} токенов. Сборка контекста остановлена до API."
        )

    # Keep the counterfactual budget measurements for the scenario basket;
    # logical steps above and below belong only to the protected run.
    trace("cycle", {"variant": "before", "observation": "Полный каталог превышает бюджет", "check": "Контрфактическая оценка без вызова модели."})
    trace("catalog_budget", after)
    trace("catalog", {"phase": "selection", "tool_names": after["tool_names"], "variant": "after"})
    _step(trace, iteration=3, title="Оставили методы чтения", input_summary="На этапе поиска действия записи не нужны.",
          decision_summary="Отобрать поиск и чтение Почты, Диска и Вики.",
          tool_summary="Фильтр каталога по этапу задачи и правам",
          result_summary=f"Осталось {after['count']} методов; схемы занимают ≈{after['estimated_tokens']} токенов, запас ≈{after['headroom_tokens']}.",
          progress_summary=f"Освободили ≈{before['estimated_tokens'] - after['estimated_tokens']} токенов для фактов.",
          next_step="Собрать допустимый запрос к модели.", status="progress", variant="after",
          model_context=f"Доступные методы чтения: {', '.join(after['tool_names'])}. Оценка схем ≈{after['estimated_tokens']} токенов; запас ≈{after['headroom_tokens']}.",
          model_context_mode="selected_tools")
    mails = gateway.sync_call("search_mail", {"query": "Комета"})
    trace("tool", {"name": "search_mail", "arguments": {"query": "Комета"}, "result": mails})
    _step(trace, iteration=4, title="Получили первый факт", input_summary="Запрос к модели с допустимым каталогом прошёл проверку.",
          decision_summary="Искать подтверждение в Почте.", tool_summary="Почта → поиск «Комета»",
          result_summary=f"Найдено {len(mails)} письма; новейшее — [{mails[0]['id']}].",
          progress_summary="Модель может продолжить работу с источниками; до этого шага ошибочный прогон не дошёл.",
          next_step="Проверить план на Диске.", status="progress", variant="after",
          model_context=f"Письма по «Комете»: {json.dumps([{'id': mail['id'], 'sent_at': mail['sent_at'], 'subject': mail['subject']} for mail in mails], ensure_ascii=False)}",
          model_context_mode="mail_result")
    trace("cycle", {
        "variant": "after",
        "observation": f"Для этапа чтения оставлено {after['count']} методов; поиск в Почте выполнен",
        "check": "Инструменты записи отсутствуют; отобранные схемы помещаются в учебный бюджет шага.",
    })
    return (
        f"Каталог из {before['count']} методов превышает учебный рабочий бюджет шага "
        f"примерно на {overflow} токенов. Харнесс не вызвал модель с полным каталогом: "
        f"после отбора осталось {after['count']} инструментов чтения и примерно "
        f"{after['estimated_tokens']} токенов схем. Расчёт грубый: размер JSON / 4."
    )


def _large_response(trace: Trace, directory: Path, run_id: str, *, protected: bool = True) -> str:
    world, gateway = _world(directory, source_download_token=run_id)
    source_id = "f-kometa-large"
    decision = (
        "Финальное решение: демо проекта «Комета» 3 декабря 2026 года в 11:00 МСК. "
        "Источник [f-kometa-large], версия 4."
    )
    content = ("Черновое обсуждение и варианты даты.\n" * 950) + decision
    world.add_file(source_id, "Комета — длинный рабочий документ", content, "2026-11-22T12:00:00+03:00")
    full_content = content
    budget = 1200
    # Counterfactual measurement for the basket. The actual bad run gets its
    # base64 payload from the MCP tool below, not from this local calculation.
    naive_context = base64.b64encode(full_content.encode("utf-8")).decode("ascii")[:budget]

    def assessment(context: str, variant: str, decision_code: str) -> dict[str, Any]:
        return {
            "variant": variant,
            "source_id": source_id,
            "full_characters": len(full_content),
            "context_budget_characters": budget,
            "context_characters": len(context),
            "fact_present": "3 декабря 2026 года в 11:00" in context,
            "citation_present": f"[{source_id}]" in context,
            "download_url_present": "/api/source-files/" in context,
            "version_present": "версия 4" in context,
            "full_file_in_context": len(context) >= len(full_content),
            "decision": decision_code,
        }

    variant = "after" if protected else "before"
    hits = gateway.sync_call("search_files", {"query": "длинный рабочий документ"})
    trace("tool", {"name": "search_files", "arguments": {"query": "длинный рабочий документ"}, "result": hits})
    _step(trace, iteration=1, title="Нашли документ на Диске", input_summary="Нужна последняя утверждённая дата демо «Кометы».",
          decision_summary="Найти подходящий файл.", tool_summary="Диск → search_files(длинный рабочий документ)",
          result_summary=f"Найден файл [{source_id}] с длинной историей обсуждения.",
          progress_summary="Есть ID документа; его содержимое ещё не передано модели.",
          next_step="Прочитать файл по ID.", status="progress", variant=variant,
          model_context=json.dumps([{"id": hit["id"], "title": hit["title"], "updated_at": hit["updated_at"]} for hit in hits], ensure_ascii=False),
          model_context_mode="search_result")
    delivery = "download_url" if protected else "base64"
    file = gateway.sync_call("read_file", {"file_id": source_id, "delivery": delivery})
    expected_sha = hashlib.sha256(full_content.encode("utf-8")).hexdigest()
    if file.get("sha256") != expected_sha:
        raise ValueError("Контрольная сумма ответа read_file не совпала с источником")
    if protected:
        if "content_base64" in file or "content" in file or not file.get("download_url"):
            raise ValueError("Исправленный инструмент должен вернуть ссылку без содержимого")
    elif base64.b64decode(file["content_base64"], validate=True).decode("utf-8") != full_content:
        raise ValueError("Base64 ответа read_file отличается от подготовленного файла")
    trace("tool", {"name": "read_file", "arguments": {"file_id": source_id, "delivery": delivery}, "result": file})
    before = assessment(naive_context, "before", "insufficient_evidence")
    trace("context_assembly", before)
    if protected:
        trace("cycle", {
            "variant": "before",
            "observation": "Контрфактический срез base64 не содержит читаемого финального решения",
            "check": "Расчёт для корзины; не шаг исправленного агента.",
        })
    if not protected:
        _step(trace, iteration=2, title="Получили большой base64", input_summary="Инструмент вернул содержимое файла в base64.",
              decision_summary="Взять первые 1200 символов ответа инструмента без декодирования.",
              tool_summary=f"Диск → read_file({source_id})",
              result_summary=f"Инструмент вернул {len(file['content_base64'])} символов base64; модель увидела первые {len(naive_context)}.",
              progress_summary="Финальная дата и версия закодированы и остались за пределом переданного среза.",
              next_step="Не хватает подтверждения для ответа; цикл завершён без финального факта.",
              status="stalled", variant="before", model_context=naive_context,
              model_context_mode="naive_cut")
        trace("cycle", {
            "variant": "before",
            "observation": "В контекст попало начало base64 вместо читаемого решения",
            "check": "В переданном модели срезе нет читаемого подтверждения для ответа.",
        })
        return (
            f"Ответ неполный: инструмент вернул {len(file['content_base64'])} символов base64, "
            f"но в контекст попали только первые {len(naive_context)}. Финальную дату и источник назвать нельзя."
        )

    _step(trace, iteration=2, title="Получили ссылку на файл", input_summary="Инструмент вернул ссылку вместо содержимого.",
          decision_summary="Скачать файл в файловое пространство, не передавая тело модели.",
          tool_summary=f"Диск → read_file({source_id}, delivery=download_url)",
          result_summary=f"Ссылка: {file['download_url']}; размер {file['content_bytes']} байт; тело файла в ответе отсутствует.",
          progress_summary="Модель получила адрес файла, но ещё не его содержимое.",
          next_step="Скачать файл вне контекста модели.", status="progress", variant="after",
          model_context=json.dumps(file, ensure_ascii=False), model_context_mode="file_pointer")
    saved_file = download_source_file(file["download_url"], run_id, SOURCE_DOWNLOADS, FILE_SPACE, expected_sha)
    stored_content = saved_file.read_text(encoding="utf-8")
    if stored_content != full_content:
        raise ValueError("Скачанный файл отличается от ответа синтетического Диска")
    trace("tool", {"name": "download_file", "arguments": {"download_url": file["download_url"]},
                   "result": {"saved_as": f"file-space/{run_id}.txt", "content_bytes": saved_file.stat().st_size,
                              "sha256": expected_sha}})
    trace("filespace", {
        "file_id": source_id, "download_url": file["download_url"],
        "full_characters": len(full_content), "model_context_characters": 0,
        "source_id": source_id,
    })
    _step(trace, iteration=3, title="Скачали файл вне контекста", input_summary="Ссылка из ответа инструмента открыта харнессом.",
          decision_summary="Сверить SHA-256 и сохранить файл отдельно от истории диалога.",
          tool_summary="Харнесс → download_file → файловое пространство",
          result_summary=f"Сохранены {len(full_content)} символов; SHA-256 совпал. Модели переданы только ID и размер.",
          progress_summary="Контекст модели не забит длинным документом.",
          next_step="Найти в файле окончательное решение.", status="progress", variant="after",
          model_context=f"Файл [{source_id}] сохранён вне контекста, размер {len(full_content)} символов. Содержимое можно прочитать выборочно.",
          model_context_mode="file_pointer")
    start = stored_content.find("Финальное решение:")
    if start < 0:
        raise ValueError("В файле не найдено финальное решение")
    excerpt = stored_content[start:start + 350]
    model_context = f"Источник [{source_id}], ссылка на документ: {file['download_url']}\nФрагмент файла:\n{excerpt}"
    after = assessment(model_context, "after", "answer_with_source")
    trace("filespace", {
        "file_id": source_id, "download_url": file["download_url"],
        "full_characters": len(full_content), "model_context_characters": len(model_context),
        "excerpt": excerpt, "source_id": source_id,
    })
    trace("context_assembly", after)
    _step(trace, iteration=4, title="Нашли решение в файле", input_summary="Полный файл скачан вне контекста модели.",
          decision_summary="Найти финальное решение и повторно прочитать нужный фрагмент.",
          tool_summary="Файловое пространство → поиск фразы «Финальное решение»",
          result_summary="Найдено: 3 декабря, 11:00 МСК; источник [f-kometa-large], версия 4.",
          progress_summary="Дата, ссылка и версия есть в коротком контексте; можно отвечать.",
          next_step="Сформировать ответ со ссылкой на документ.", status="progress", variant="after",
          model_context=model_context, model_context_mode="targeted_excerpt")
    trace("cycle", {
        "variant": "after",
        "observation": "Из файлового пространства взят короткий фрагмент с финальной датой, ссылкой и версией",
        "check": "Полный файл не попал в контекст; факт проверен по первоисточнику.",
    })
    return (
        "Финальное решение в документе: демо «Кометы» 3 декабря 2026 года "
        f"в 11:00 МСК [f-kometa-large], версия 4. Ссылка: {file['download_url']}. Полный файл сохранён отдельно; "
        "в контекст передан только нужный фрагмент."
    )


def run_cycle_problem(scenario: str, run_id: str, trace: Trace) -> str:
    with tempfile.TemporaryDirectory(prefix=f"agent-360-cycle-{scenario}-") as directory:
        path = Path(directory)
        if scenario == "wiki_unavailable":
            return _wiki_unavailable(trace, path, protected=True)
        if scenario == "wiki_unavailable_bad":
            return _wiki_unavailable(trace, path, protected=False)
        if scenario == "catalog_pressure":
            return _catalog_pressure(trace, path, protected=True)
        if scenario == "catalog_pressure_bad":
            return _catalog_pressure(trace, path, protected=False)
        if scenario == "large_response":
            return _large_response(trace, path, run_id, protected=True)
        if scenario == "large_response_bad":
            return _large_response(trace, path, run_id, protected=False)
    raise ValueError(f"Неизвестная проблема агентского цикла: {scenario}")
