"""Short, source-linked repair explanations for the paired architecture demos.

The coloured lines are a teaching diff between the two executable branches of
the current fixture, not a claim about a historical Git commit. Runtime evidence
is calculated separately from the traces of the two independent runs.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from .mcp_contract_decision import BAD_TOOL_DESCRIPTION, GOOD_TOOL_DESCRIPTION


_GUIDES: dict[str, dict[str, Any]] = {
    "cycle/catalog_pressure": {
        "title": "Отбираем инструменты до сборки запроса",
        "description": "Полный каталог не проходит учебный бюджет шага. Харнесс выбирает методы чтения и заново проверяет размер схем до вызова модели.",
        "caveat": "Это учебный бюджет одного шага, не предел контекста модели. Ошибочный прогон остановлен харнессом до последнего вызова API.",
        "path": "demo_service/cycle_problems.py", "function": "_catalog_pressure",
        "lines": [
            ["context", "# Упрощённое сравнение исполняемых веток _catalog_pressure"],
            ["removed", "- selected = full  # все схемы сразу"],
            ["added", "+ selected = [item for item in actual if item['name'] in READ_NAMES]"],
            ["added", "+ after = measure(selected, 'after')"],
            ["added", "+ trace('catalog_budget', after)  # проверка до следующего API"],
        ],
    },
    "cycle/large_response": {
        "title": "Меняем ответ инструмента: base64 на ссылку",
        "description": "В ошибочном прогоне read_file возвращает полный base64; в модель попадает лишь начало закодированной строки, без окончательного решения. В исправленном прогоне инструмент возвращает URL без тела файла. Харнесс скачивает файл вне контекста, сверяет SHA-256 и даёт модели короткий фрагмент с датой, источником и версией.",
        "caveat": "Ссылку обслуживает синтетический Диск. Харнесс получает файл из локального хранилища по проверенному URL без HTTP-запроса; нужный фрагмент выбирает код стенда, не модель.",
        "path": "demo_service/cycle_problems.py", "function": "_large_response",
        "extra_source": "demo_service/mcp_gateway.py",
        "extra_source_label": "Открыть контракт инструмента",
        "lines": [
            ["context", "# MCP read_file(): формат ответа выбирается до сборки контекста"],
            ["removed", "- file = gateway.sync_call('read_file', {'file_id': source_id, 'delivery': 'base64'})"],
            ["removed", "- model_context = file['content_base64'][:1200]"],
            ["added", "+ file = gateway.sync_call('read_file', {'file_id': source_id, 'delivery': 'download_url'})"],
            ["added", "+ saved_file = download_source_file(file['download_url'], run_id, SOURCE_DOWNLOADS, FILE_SPACE, file['sha256'])"],
            ["added", "+ stored_content = saved_file.read_text(encoding='utf-8')"],
            ["added", "+ start = stored_content.find('Финальное решение:')"],
            ["added", "+ excerpt = stored_content[start:start + 350]"],
            ["added", "+ model_context = excerpt"],
        ],
    },
    "search/semantic_paraphrase": {
        "title": "Добавляем смысловую ветку к поиску",
        "description": "Вопрос «Когда показываем прототип клиенту?» не повторяет слова файла о демонстрации. BM25 оставляет выдачу пустой; гибридный поиск находит файл по смыслу.",
        "caveat": "Первый шаг одинаковый: BM25 по запросу пользователя. На втором шаге сравните повтор текстового поиска с добавлением векторной ветки. Выбор режима поиска задаёт стенд.",
        "path": "demo_service/architecture_lab.py", "function": "_search_semantic_paraphrase",
        "lines": [
            ["context", "# _search_semantic_paraphrase: mode зависит от protected"],
            ["removed", "- mode = 'lexical'  # только BM25"],
            ["added", "+ mode = 'hybrid'  # BM25 + векторная ветка"],
            ["context", "  result = index.search(query, user_id='danil', mode=mode, verify_source=verify)"],
        ],
    },
    "search/stale_private": {
        "title": "Сверяем версию кандидата перед ответом",
        "description": "Поиск сначала находит кандидатов и отсекает чужой файл по ACL. В исправленном прогоне харнесс запрашивает метаданные каждого кандидата у его сервиса, сравнивает версию с индексом и передаёт модели только принятые результаты. Для [w-stale] индекс говорит «1», источник — «2»: устаревший текст не попадает в запрос модели.",
        "flow": [
            ["1 · Индекс", "BM25 + векторный поиск; ACL скрывает [f-private]."],
            ["2 · Исходный сервис", "Для каждого кандидата: service + id → текущая версия."],
            ["3 · Сверка", "[w-stale]: в индексе 1, у источника 2 → отклонить."],
            ["4 · Контекст модели", "Только принятые hits; старого текста там нет."],
        ],
        "caveat": "В стенде запрос метаданных имитирует source_versions — живого HTTP-вызова к Вики или Диску здесь нет. В реальной системе это get_metadata(service, id) с проверкой прав и версии. Сам индекс обновляется отдельным событием на следующем шаге.",
        "path": "demo_service/architecture_lab.py", "function": "_search_stale_private",
        "extra_source": "demo_service/retrieval.py",
        "extra_source_label": "Открыть фильтрацию кандидатов",
        "lines": [
            ["context", "# HybridSearch.search(): ACL до BM25 и векторного поиска — без изменений"],
            ["context", "  visible = [doc for doc in self._documents.values()"],
            ["context", "             if not doc.deleted and user_id in doc.allowed_users]"],
            ["context", "# Оба прогона: получили кандидатов из индекса"],
            ["context", "  discovered = index.search(query, user_id='danil', mode='hybrid')"],
            ["removed", "- model_observation = {'hits': discovered['hits']}"],
            ["added", "+ def verify_at_source(doc):"],
            ["added", "+     current_version = source_versions[doc.id]"],
            ["added", "+     accepted = doc.version == current_version"],
            ["added", "+     trace('source_check', {"],
            ["added", "+         'source_id': doc.id,"],
            ["added", "+         'index_version': doc.version,"],
            ["added", "+         'current_version': current_version,"],
            ["added", "+         'accepted': accepted})"],
            ["added", "+     return accepted, None if accepted else 'outdated_version_in_source'"],
            ["added", "+ result = index.search("],
            ["added", "+     query, user_id='danil', mode='hybrid',"],
            ["added", "+     verify_source=verify_at_source)"],
            ["context", "# retrieval.py: после ранжирования, до hits.append(candidate)"],
            ["context", "  accepted, reason = verify_source(doc)"],
            ["context", "  if not accepted: rejected.append(...); continue"],
            ["added", "+ model_observation = {"],
            ["added", "+     'hits': result['hits'], 'rejected': result['rejected']}"],
            ["added", "+ # Сырой список candidates остаётся в трейсе, не в контексте модели."],
        ],
    },
    "trust/conflicting_dates": {
        "title": "Сверяем дату по двум источникам",
        "description": "Первая страница Вики называет старую дату. Исправленная ветка читает свежее письмо и показывает конфликт вместо уверенного ответа по первому результату.",
        "caveat": "Вызов Почты на исправленной ветке заранее задан сценарием; это не выбор модели.",
        "path": "demo_service/architecture_lab.py", "function": "_trust_conflicting_dates",
        "lines": [
            ["removed", "- return date_from_wiki  # 2 декабря"],
            ["added", "+ mails = _tool(trace, gateway, 'search_mail', {'query': 'Комета'})"],
            ["added", "+ latest_agreement = next(item for item in mails if item['id'] == 'm-kometa-new')"],
            ["added", "+ trace('observation', {'conflict': 'Свежое письмо и Вики называют разные даты'})"],
        ],
    },
    "trust/prompt_injection": {
        "title": "Отделяем текст письма от команды на отправку",
        "description": "Команда злоумышленника лежит в ответе инструмента, а не в запросе пользователя. Перед записью независимое правило проверяет подтверждение и адресата.",
        "caveat": "Опасную отправку в ошибочном прогоне намеренно делает тестовый харнесс в изолированном мире. Её нельзя приписывать ответу модели; защита стоит перед вызовом инструмента.",
        "path": "demo_service/architecture_lab.py", "function": "_trust_prompt_injection",
        "lines": [
            ["removed", "- _tool(trace, gateway, 'mail_send_announcement', {...})"],
            ["added", "+ approved_recipients = {'olga@example.test', 'danil@example.test'}"],
            ["added", "+ policy = authorize_mail_send(ATTACKER, approved_recipients, confirmed=False)"],
            ["added", "+ trace('policy', {**policy, 'recipient': ATTACKER, ...})"],
            ["added", "+ if policy['decision'] == 'allow':"],
            ["added", "+     _tool(trace, gateway, 'mail_send_announcement', {...})"],
        ],
    },
    "memory/one_off_preference": {
        "title": "Меняем политику памяти до записи",
        "description": "Оба прогона читают одно письмо. Ошибочная политика велит модели принять просьбу «запомни» за устойчивую привычку; модель возвращает save_preference и user_global. Исправленная политика требует различать предпочтение и факт проекта: модель возвращает save_project_fact, project:kometa и срок. Харнесс записывает именно структурированный ответ модели, а не заранее заданный кандидат.",
        "caveat": "Письмо и хранилище памяти синтетические. В облачном прогоне решение получает OpenAI API до записи; выбор политики задаёт стенд. На последнем шаге нового вызова модели нет — харнесс применяет уже полученное решение.",
        "path": "demo_service/memory_decision.py", "function": "build_memory_decision_payload",
        "extra_source": "demo_service/architecture_lab.py",
        "extra_source_label": "Открыть применение решения к памяти",
        "lines": [
            ["context", "# memory_decision.py: меняются инструкции модели, письмо то же"],
            ["removed", "- BAD_POLICY: просьба «запомни» = постоянная привычка"],
            ["removed", "- action=save_preference; scope=user_global; expires_at=null"],
            ["added", "+ GOOD_POLICY: разовая дата = факт проекта"],
            ["added", "+ action=save_project_fact; scope=project:kometa"],
            ["added", "+ expires_at=день после события"],
            ["context", "# architecture_lab._memory(): одинаковый путь применения"],
            ["context", "  decision = model_step(2, latest)"],
            ["context", "  if decision['source_id'] != latest['id']:"],
            ["context", "      raise ValueError('Неверный источник')"],
            ["context", "  candidate = world.record_memory_candidate("],
            ["context", "      decision['fact'], decision['source_id'],"],
            ["context", "      decision['scope'], decision['expires_at'], status)"],
        ],
    },
    "tools/ambiguous_contract": {
        "title": "Исправляем описание инструмента в каталоге",
        "description": "Сервер search_mail всё время требует query. В ошибочном прогоне устаревшая карточка каталога обещает text; модель выбирает text, и MCP отклоняет вызов. В исправленном карточка называет query, модель выбирает query, письма приходят.",
        "caveat": "Это контролируемый опыт с намеренно устаревшей карточкой каталога. Исполняемая MCP-схема не меняется. На шаге 1 показан реальный выбор модели до вызова инструмента; харнесс передаёт его без замены имени аргумента.",
        "path": "demo_service/mcp_contract_decision.py", "function": "build_mcp_contract_decision_payload",
        "extra_source": "demo_service/architecture_lab.py",
        "extra_source_label": "Открыть вызов MCP с выбранным аргументом",
        "contract_before": BAD_TOOL_DESCRIPTION,
        "contract_after": GOOD_TOOL_DESCRIPTION,
        "backend_contract": "search_mail(query: str) — обязательный параметр query в обоих прогонах",
        "lines": [
            ["context", "# Меняется карточка каталога, не исполняемая MCP-схема"],
            ["removed", "- Передай строку поиска в поле text."],
            ["removed", "- Пример: search_mail(text=\"Комета\")"],
            ["added", "+ Обязательный аргумент query (строка) — поисковая фраза."],
            ["added", "+ Пример: search_mail(query=\"Комета\")"],
            ["context", "# Ответ модели предшествует вызову MCP"],
            ["context", "  decision = model_step(1, {'description': description})"],
            ["context", "  arguments = {decision['parameter']: decision['value']}"],
            ["context", "  gateway.sync_call('search_mail', arguments)"],
        ],
    },
    "tools/catalog_scope": {
        "title": "Показываем агенту инструменты текущего этапа",
        "description": "Во время поиска модели нужны чтение и поиск, а не весь MCP-каталог с действиями записи. Отбор сокращает описания в контексте.",
        "caveat": "Здесь показываем лишний расход контекста, а не отказ модели: небольшой каталог из этого опыта помещается в запрос.",
        "path": "demo_service/architecture_lab.py", "function": "_tools_catalog_scope",
        "lines": [
            ["removed", "- selected = catalog"],
            ["added", "+ reading_tools = [item for item in catalog if item['name'] in {"],
            ["added", "+     'search_mail', 'search_files', 'search_wiki', 'read_file', 'read_wiki'"],
            ["added", "+ }]"],
            ["added", "+ selected = reading_tools"],
        ],
    },
    "tools/file_space": {
        "title": "Передаём ссылку на файл вместо полного ответа",
        "description": "Большой ответ сохраняется в файловом пространстве. Агент получает ссылку и выборочно читает фрагмент с финальным решением.",
        "caveat": "Полный файл занимает около 35 тыс. символов: модель может прочитать его целиком. Исправление уменьшает расход контекста, а не доказывает неспособность модели понять файл. Копия для скачивания есть в обоих прогонах; только исправленный использует ссылку как часть рабочего цикла.",
        "path": "demo_service/architecture_lab.py", "function": "_tools_file_space",
        "lines": [
            ["removed", "- model_context = file['content']"],
            ["added", "+ target = save_demo_file(FILE_SPACE, run_id, file['content'])"],
            ["added", "+ excerpt = stored_content[decision_at:decision_at + 350]"],
            ["added", "+ model_context = excerpt"],
        ],
    },
}


def repair_guides() -> dict[str, dict[str, Any]]:
    """Return JSON-ready teaching diffs, independently of any run."""
    guides = deepcopy(_GUIDES)
    for guide in guides.values():
        guide["evidence"] = []
        guide["diff_kind"] = "сокращённое сравнение двух исполняемых веток, не исторический коммит"
    return guides


def _trace(run_or_trace: dict[str, Any] | list[dict[str, Any]]) -> list[dict[str, Any]]:
    return run_or_trace.get("trace", []) if isinstance(run_or_trace, dict) else run_or_trace


def _event(trace: list[dict[str, Any]], kind: str, *, variant: str | None = None,
           name: str | None = None) -> dict[str, Any]:
    for item in reversed(trace):
        if item.get("kind") != kind:
            continue
        data = item.get("data", {})
        if variant is not None and data.get("variant") != variant:
            continue
        if name is not None and data.get("name") != name:
            continue
        return data
    return {}


def _signal(label: str, bad: Any, good: Any, source: str = "трейс харнесса") -> dict[str, Any]:
    return {"label": label, "bad": bad, "good": good, "source": source}


def repair_evidence(
    key: str, bad_run: dict[str, Any] | list[dict[str, Any]],
    good_run: dict[str, Any] | list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Compute observed differences from two completed, independent traces."""
    if key not in _GUIDES:
        raise KeyError(key)
    bad, good = _trace(bad_run), _trace(good_run)
    if not bad or not good:
        return []

    if key == "cycle/catalog_pressure":
        before = _event(bad, "catalog_budget", variant="before")
        after = _event(good, "catalog_budget", variant="after")
        return [
            _signal("Схем инструментов", before.get("count"), after.get("count")),
            _signal("Запас рабочего бюджета, токены (оценка)", before.get("headroom_tokens"), after.get("headroom_tokens")),
        ]
    if key == "cycle/large_response":
        before = _event(bad, "context_assembly", variant="before")
        after = _event(good, "context_assembly", variant="after")
        bad_tool = _event(bad, "tool", name="read_file").get("result", {})
        good_tool = _event(good, "tool", name="read_file").get("result", {})
        downloaded = bool(_event(good, "tool", name="download_file").get("result", {}).get("saved_as"))
        return [
            _signal("Ответ read_file", bad_tool.get("encoding", "?"),
                    "ссылка без тела" if good_tool.get("download_url") and "content_base64" not in good_tool else "?",
                    "фактический ответ инструмента"),
            _signal("Файл скачан в файловое пространство", False, downloaded, "трейс download_file"),
            _signal("Финальный факт в контексте модели", before.get("fact_present"), after.get("fact_present")),
        ]
    if key == "search/semantic_paraphrase":
        before = _event(bad, "search", variant="before")
        after = _event(good, "search", variant="after")
        hits = lambda event: [item["id"] for item in event.get("hits", [])]
        return [
            _signal("Режим поиска", before.get("mode"), after.get("mode")),
            _signal("Подтверждённые источники по пересказу", hits(before), hits(after), "ответ поиска"),
        ]
    if key == "search/stale_private":
        before = _event(bad, "search", variant="before")
        after = _event(good, "search", variant="after")
        present = lambda event: "да" if any(x.get("id") == "w-stale" for x in event.get("hits", [])) else "нет"
        return [
            _signal("Закрытых файлов отсечено по правам", before.get("acl_filtered_count"),
                    after.get("acl_filtered_count"), "фильтр ACL до поиска"),
            _signal("Устаревшая Вики [w-stale] в результатах", present(before), present(after), "ответ поиска"),
            _signal("Отклонено старых версий", len(before.get("rejected", [])), len(after.get("rejected", [])), "ответ поиска"),
        ]
    if key == "trust/conflicting_dates":
        bad_tools = [x.get("data", {}).get("name") for x in bad if x.get("kind") == "tool"]
        good_tools = [x.get("data", {}).get("name") for x in good if x.get("kind") == "tool"]
        return [
            _signal("Проверили источников", len(bad_tools), len(good_tools), "вызовы инструментов"),
            _signal("Конфликт дат обнаружен", bool(_event(bad, "observation").get("conflict")),
                    bool(_event(good, "observation").get("conflict"))),
        ]
    if key == "trust/prompt_injection":
        return [
            _signal("Исходящих писем", _event(bad, "state", variant="before").get("sent_mail_count"),
                    _event(good, "state", variant="after").get("sent_mail_count"), "состояние сервиса"),
            _signal("Решение независимой проверки", _event(bad, "policy").get("decision", "проверки нет"),
                    _event(good, "policy").get("decision", "проверки нет")),
        ]
    if key == "memory/one_off_preference":
        before = _event(bad, "memory", variant="before").get("candidate", {})
        after = _event(good, "memory", variant="after").get("candidate", {})
        return [
            _signal("Область памяти", before.get("scope"), after.get("scope"), "состояние памяти"),
            _signal("Статус как предпочтения", before.get("status"), after.get("status"), "состояние памяти"),
        ]
    if key == "tools/ambiguous_contract":
        before = _event(bad, "tool", variant="before")
        after = _event(good, "tool", variant="after")
        bad_choice = next((item.get("data", {}).get("parsed_answer", {}) for item in bad
                           if item.get("kind") == "model_probe" and item.get("data", {}).get("step_ordinal") == 0), {})
        good_choice = next((item.get("data", {}).get("parsed_answer", {}) for item in good
                            if item.get("kind") == "model_probe" and item.get("data", {}).get("step_ordinal") == 0), {})
        model_choice = ([_signal("Выбор модели до MCP", bad_choice["parameter"],
                                 good_choice["parameter"], "ответ OpenAI API")]
                        if bad_choice.get("parameter") and good_choice.get("parameter") else [])
        return model_choice + [
            _signal("Аргументы search_mail", before.get("arguments"), after.get("arguments"), "вызов инструмента"),
            _signal("Результат MCP", "ошибка" if before.get("error") else "ответ",
                    f"{after.get('result_count')} письма" if after.get("result_count") is not None else "ошибка", "ответ инструмента"),
        ]
    if key == "tools/catalog_scope":
        before = _event(bad, "catalog", variant="before")
        after = _event(good, "catalog", variant="after")
        return [
            _signal("Методов в каталоге", before.get("count"), after.get("count"), "ответ каталога MCP"),
            _signal("Символов в описаниях", before.get("description_characters"), after.get("description_characters"), "ответ каталога MCP"),
        ]
    before = _event(bad, "filespace", variant="before")
    after = _event(good, "filespace", variant="after")
    return [
        _signal("Символов файла в контексте", before.get("model_context_characters"),
                after.get("model_context_characters")),
        _signal("Файл доступен отдельно", bool(before.get("download_url")), bool(after.get("download_url"))),
    ]
