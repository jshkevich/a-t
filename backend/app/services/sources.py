"""Проверяемые источники фактов отчёта.

Модуль не меняет вердикты и confidence. Он связывает уже рассчитанный профиль
с исходными сообщениями: точные цитаты становятся `message`, а статистические
выводы — `conversation` с областью и фильтром расчёта. Старые evidence-строки
остаются в API для совместимости.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

from app.schemas import ReportSource

SOURCE_SCHEMA_VERSION = "a-t/report-sources/v7"


def _norm(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().casefold()


def _quotes(values: Any) -> list[str]:
    out: list[str] = []
    if isinstance(values, str):
        return [values] if values.strip() else []
    if not isinstance(values, (list, tuple)):
        return out
    for value in values:
        if isinstance(value, str):
            if value.strip():
                out.append(value)
        elif isinstance(value, dict):
            quote = value.get("quote") or value.get("text") or value.get("phrase")
            if quote and str(quote).strip():
                out.append(str(quote))
    return out


def _unique_sources(sources: Iterable[dict]) -> list[dict]:
    out: list[dict] = []
    seen: set[tuple] = set()
    for source in sources:
        key = (
            source.get("kind"),
            source.get("chatIndex"),
            source.get("messageId"),
            source.get("messageIndex"),
            source.get("label"),
            source.get("quote"),
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(source)
    return out


class SourceRegistry:
    def __init__(
        self,
        messages: list[str],
        message_meta: list[dict] | None,
        dates: list[str] | None,
        subscriptions: list[str] | None,
        profile_history: dict | None,
        chat_index: int | None,
    ) -> None:
        self.messages = [str(message or "") for message in messages]
        self.dates = [str(value or "") for value in (dates or [])]
        self.subscriptions = [str(value or "") for value in (subscriptions or []) if str(value or "").strip()]
        self.profile_history = profile_history or {}
        self.chat_index = chat_index
        self.meta = list(message_meta or [])
        self.available = bool(self.meta) and chat_index is not None

    def message_ref(self, index: int, quote: str = "") -> dict:
        meta = self.meta[index] if index < len(self.meta) else {}
        date = str(meta.get("rawDate") or (self.dates[index] if index < len(self.dates) else "") or "")
        message_id = meta.get("messageId")
        raw_index = meta.get("messageIndex")
        return ReportSource(
            kind="message",
            chatIndex=self.chat_index,
            messageId=message_id,
            messageIndex=int(raw_index) if raw_index is not None else index,
            date=date,
            author=str(meta.get("author") or ""),
            authorId=str(meta.get("authorId") or ""),
            quote=str(quote or self.messages[index])[:1000],
            label=f"Сообщение №{message_id}" if message_id is not None else f"Сообщение {index + 1}",
        ).model_dump(exclude_none=True)

    def aggregate(
        self,
        indices: Iterable[int] | None = None,
        *,
        label: str = "Переписка, использованная для расчёта",
        filters: dict[str, Any] | None = None,
    ) -> dict:
        selected = sorted(set(index for index in (indices if indices is not None else range(len(self.messages))) if 0 <= index < len(self.messages)))
        dated = [
            (self.dates[index] if index < len(self.dates) else "")
            or str((self.meta[index] if index < len(self.meta) else {}).get("rawDate") or "")
            for index in selected
        ]
        dated = [value for value in dated if value]
        ordinals = [int((self.meta[index] if index < len(self.meta) else {}).get("messageIndex", index)) for index in selected]
        source_filter = {"schema": SOURCE_SCHEMA_VERSION, **(filters or {})}
        if not self.available:
            source_filter["sourceScope"] = "unavailable"
        return ReportSource(
            kind="conversation",
            chatIndex=self.chat_index,
            label=label,
            count=len(selected),
            dateFrom=min(dated) if dated else "",
            dateTo=max(dated) if dated else "",
            messageIndexFrom=min(ordinals) if ordinals else None,
            messageIndexTo=max(ordinals) if ordinals else None,
            filter=source_filter,
        ).model_dump(exclude_none=True)

    def event_aggregate(
        self,
        count: int,
        date_values: Iterable[str],
        *,
        label: str,
        filters: dict[str, Any] | None = None,
    ) -> dict:
        """Агрегат событий активности, включая медиа без текста и форварды."""
        dates = sorted(str(value) for value in date_values if value)
        source_filter = {"schema": SOURCE_SCHEMA_VERSION, **(filters or {})}
        if not self.available:
            source_filter["sourceScope"] = "unavailable"
        return ReportSource(
            kind="conversation",
            chatIndex=self.chat_index,
            label=label,
            count=max(0, int(count)),
            dateFrom=dates[0] if dates else "",
            dateTo=dates[-1] if dates else "",
            filter=source_filter,
        ).model_dump(exclude_none=True)

    def match_indices(self, quote: str) -> list[int]:
        needle = _norm(quote)
        if not needle:
            return []
        matches: list[int] = []
        for index, text in enumerate(self.messages):
            haystack = _norm(text)
            # Цитаты модулей нередко обрезаны до 160/220 символов или
            # нормализуют пробелы. Поэтому проверяем вхождение в обе стороны.
            if needle and (needle in haystack or (len(haystack) >= 40 and haystack in needle)):
                matches.append(index)
        return matches

    def resolve(self, quotes: Any, *, fallback_label: str = "Переписка, использованная для расчёта", prefer_subscriptions: bool = False) -> list[dict]:
        refs: list[dict] = []
        matched: list[int] = []
        subscription_names = {_norm(name) for name in self.subscriptions}
        for quote in _quotes(quotes):
            is_subscription = _norm(quote) in subscription_names
            if is_subscription and prefer_subscriptions:
                refs.append(ReportSource(
                    kind="subscription",
                    quote=quote,
                    label=f"Подписка: {quote}",
                    field="subscriptions",
                ).model_dump(exclude_none=True))
                continue
            indices = self.match_indices(quote)
            if not indices and is_subscription:
                refs.append(ReportSource(
                    kind="subscription",
                    quote=quote,
                    label=f"Подписка: {quote}",
                    field="subscriptions",
                ).model_dump(exclude_none=True))
                continue
            for index in indices:
                matched.append(index)
                refs.append(self.message_ref(index, quote))
        if refs:
            return _unique_sources(refs)
        return [self.aggregate(label=fallback_label)]

    def resolve_indices(self, indices: Iterable[int], *, label: str, filters: dict[str, Any] | None = None) -> list[dict]:
        selected = sorted(set(indices))
        if not selected:
            return [self.aggregate(label=label, filters=filters)]
        if len(selected) <= 20:
            return [self.message_ref(index) for index in selected]
        return [self.aggregate(selected, label=label, filters=filters)]

    def keyword(self, value: str) -> list[dict]:
        needle = _norm(value)
        if not needle:
            return [self.aggregate(label="Сообщения для ключевого слова")]
        # Слово могло быть лемматизировано. Ищем точное вхождение, затем
        # первые 5 символов корня; ограничение сохраняет проверяемость.
        indices = [index for index, text in enumerate(self.messages) if needle in _norm(text)]
        if not indices and len(needle) >= 5:
            root = needle[:5]
            indices = [index for index, text in enumerate(self.messages) if root in _norm(text)]
        return self.resolve_indices(indices, label=f"Сообщения со словом «{value}»", filters={"keyword": value, "method": "keyword-v1"})

    def pattern(self, label: str) -> list[dict]:
        lower = label.casefold()
        indices: list[int] = []
        filters: dict[str, Any] = {"pattern": label, "method": "pattern-v1"}
        if "говорит" in lower:
            match = re.search(r"«([^»]+)»", label)
            marker = match.group(1) if match else ""
            if marker:
                indices = [index for index, text in enumerate(self.messages) if _norm(marker) in _norm(text)]
                filters["marker"] = marker
        elif "вопрос" in lower:
            indices = [index for index, text in enumerate(self.messages) if "?" in text]
            filters["contains"] = "?"
        elif "многоточ" in lower:
            indices = [index for index, text in enumerate(self.messages) if "..." in text or "…" in text]
            filters["contains"] = ["...", "…"]
        elif "восклиц" in lower:
            indices = [index for index, text in enumerate(self.messages) if "!" in text]
            filters["contains"] = "!"
        elif "капс" in lower:
            indices = [index for index, text in enumerate(self.messages) if len(text) > 5 and sum(char.isupper() for char in text) >= 0.5 * max(1, sum(char.isalpha() for char in text))]
            filters["uppercaseShare"] = 0.5
        return self.resolve_indices(indices, label=f"Сообщения для паттерна «{label}»", filters=filters)


def build_report_sources(
    profile: dict,
    messages: list[str],
    message_meta: list[dict] | None = None,
    dates: list[str] | None = None,
    subscriptions: list[str] | None = None,
    profile_history: dict | None = None,
    chat_index: int | None = None,
    activity_datetimes: list | None = None,
    activity_event_count: int | None = None,
    discovery_messages: list[str] | None = None,
    discovery_message_meta: list[dict] | None = None,
    discovery_dates: list[str] | None = None,
) -> dict[str, list[dict]]:
    registry = SourceRegistry(messages, message_meta, dates, subscriptions, profile_history, chat_index)
    discovery_registry = SourceRegistry(
        discovery_messages if discovery_messages is not None else messages,
        discovery_message_meta if discovery_message_meta is not None else message_meta,
        discovery_dates if discovery_dates is not None else dates,
        subscriptions,
        profile_history,
        chat_index,
    )
    result: dict[str, list[dict]] = {}
    meta = profile.get("meta") or {}
    all_indices = list(range(len(messages)))
    dated_indices = [index for index in all_indices if index < len(registry.dates) and registry.dates[index]]

    def put(key: str, sources: list[dict]) -> None:
        result[key] = _unique_sources(sources)

    conversation = registry.aggregate(label="Вся переписка, использованная для профиля")
    put("summary", [conversation])
    put("meta", [conversation])
    put("demographics.context", [conversation])
    put("limitations", [ReportSource(kind="policy", field="report.disclaimer", label="Методические ограничения профайлера").model_dump(exclude_none=True), conversation])
    if meta.get("scope") == "chat":
        activity = profile.get("activity") or {}
        put("activity", [registry.event_aggregate(
            int(activity.get("totalWithDates") or 0),
            activity_datetimes or [],
            label="События чата с датами для графика активности",
            filters={"method": "activity-v1", "validDate": True, "includeMediaOnly": True, "includeForwarded": True, "excludeService": True},
        )])
    else:
        put("activity", [registry.aggregate(dated_indices, label="Сообщения с датами для графика активности", filters={"method": "activity-v1", "validDate": True})])
    put("activity.chronotype", result["activity"])
    put("activity.activeWindow", result["activity"])
    put("activity.timezone", result["activity"])

    # Предел выборки повторяет emotions._emotion_details.
    sample_size = max(1, int(meta.get("sentimentSampleSize") or len(messages)))
    sentiment_indices = all_indices[-sample_size:]
    put("communication.sentiment", [registry.aggregate(sentiment_indices, label="Выборка сообщений для тональности", filters={"method": "sentiment-v1", "sample": "last", "limit": sample_size})])
    sentiment = ((profile.get("nlpAnalysis") or {}).get("sentiment") or {})
    put("communication.sentiment.negative", registry.resolve(sentiment.get("negativeExamples"), fallback_label="Негативные примеры из выборки тональности"))
    put("communication.profanity", registry.resolve(sentiment.get("profanity", {}).get("examples"), fallback_label="Все сообщения проверки мата"))
    put("communication.aggression", registry.resolve(sentiment.get("aggression", {}).get("examples"), fallback_label="Все сообщения проверки угроз"))
    put("communication.style", [registry.aggregate(label="Сообщения, по которым построен стиль переписки", filters={"method": "style-chunks-v1"})])
    put("communication.patterns", [registry.aggregate(label="Сообщения, по которым посчитаны речевые паттерны", filters={"method": "patterns-v1"})])
    put("communication.keywords", [registry.aggregate(label="Сообщения, по которым посчитаны ключевые слова", filters={"method": "keywords-v1"})])

    nlp = profile.get("nlpAnalysis") or {}
    for index, item in enumerate(nlp.get("speechPatterns") or []):
        put(f"communication.pattern.{index}", registry.pattern(str(item.get("pattern") or "")))
    for index, item in enumerate(nlp.get("keywords") or []):
        put(f"communication.keyword.{index}", registry.keyword(str(item.get("keyword") or "")))

    for index, item in enumerate(profile.get("topicsAndInterests") or []):
        put(f"interests.{index}", registry.resolve(
            (item or {}).get("evidence"),
            fallback_label=f"Сообщения кластера темы «{item.get('name') or ''}»",
            prefer_subscriptions=(item or {}).get("source") in {"subscriptions", "both"},
        ))
    put("interests", [registry.aggregate(label="Сообщения, по которым построены темы", filters={"method": "interests-clustering-v1"})])

    risk_status = str(meta.get("riskStatus") or "completed")
    risk_categories = (profile.get("riskCategories") or []) if risk_status == "completed" else []
    discovery = profile.get("riskDiscovery") or {}
    discovery_enabled = meta.get("riskMode") == "high-recall"
    discovery_hits = (
        (discovery.get("hits") or [])
        if discovery_enabled and discovery.get("status") in {"completed", "partial"}
        else []
    )
    if discovery_enabled and discovery.get("status") in {"completed", "partial"}:
        discovery_refs = []
        discovery_by_category: dict[str, list[dict]] = {}
        raw_to_index = {
            int(item.get("messageIndex")): index
            for index, item in enumerate(discovery_registry.meta)
            if item.get("messageIndex") is not None
        }
        id_to_index = {
            str(item.get("messageId")): index
            for index, item in enumerate(discovery_registry.meta)
            if item.get("messageId") is not None
        }
        for hit in discovery_hits:
            try:
                raw_index = int(hit.get("messageIndex"))
            except (TypeError, ValueError):
                continue
            index = raw_to_index.get(raw_index)
            if index is None and hit.get("messageId") is not None:
                index = id_to_index.get(str(hit.get("messageId")))
            if index is None and 0 <= raw_index < len(discovery_registry.messages):
                index = raw_index
            if index is None:
                continue
            refs = [discovery_registry.message_ref(index, str(hit.get("quote") or ""))]
            put(f"risk.discovery.{hit.get('id') or raw_index}", refs)
            discovery_refs.extend(refs)
            category = str(hit.get("category") or "other")
            discovery_by_category.setdefault(category, []).extend(refs)
        for category, refs in discovery_by_category.items():
            put(f"risk.discovery.category.{category}", refs)
        put(
            "risk.discovery",
            [discovery_registry.aggregate(
                discovery.get("scannedCorpusIndexes"),
                label="Сообщения, проверенные high-recall поиском категорий",
                filters={
                    "method": "risk-discovery-v1",
                    "mode": discovery.get("mode") or "high-recall",
                    "scannedMessages": int(discovery.get("scannedMessages") or 0),
                    "scannedSegments": int(discovery.get("scannedSegments") or 0),
                    "returned": int(discovery.get("returned") or 0),
                    "truncated": bool(discovery.get("truncated")),
                },
            ), *discovery_refs],
        )
        if discovery_hits and not risk_categories:
            put("risk.unconfirmed", discovery_refs)
    elif discovery_enabled and discovery.get("status") in {"disabled", "error"}:
        discovery_source = ReportSource(
            kind="policy",
            field="risk.discovery.status",
            label="Статус поиска сообщений-кандидатов",
            quote=str(discovery.get("note") or ""),
        ).model_dump(exclude_none=True)
        put("risk.discovery", [discovery_source])

    if risk_status == "completed":
        confirmed_refs: list[dict] = []
        for item in risk_categories:
            category = str(item.get("category") or "risk")
            refs = registry.resolve(item.get("evidence"), fallback_label=f"Сообщения категории «{item.get('name') or category}»")
            if item.get("legalBasis"):
                refs.append(ReportSource(kind="policy", field="legalBasis", label="Нормативная база из risk_policy.json", quote=str(item["legalBasis"])).model_dump(exclude_none=True))
            put(f"risk.{category}", refs)
            confirmed_refs.extend(refs)
        if confirmed_refs:
            put("risk.confirmed", confirmed_refs)
        put("risk", [registry.aggregate(label="Сообщения, проверенные каскадом категорий", filters={"method": "risk-cascade-v1"})])
        if not risk_categories and not discovery_enabled:
            put("risk.empty", result["risk"])
    else:
        # «Не проверялось» — не отрицательный результат сканирования. Источник
        # этой строки — статус/политика, а не область якобы просканированных
        # сообщений и не пустая выдача.
        risk_source = ReportSource(
            kind="policy",
            field="risk.status",
            label="Статус проверки категорий риска",
            quote=str(meta.get("riskNote") or ""),
        ).model_dump(exclude_none=True)
        put("risk", [risk_source])
        put("risk.notPerformed", [risk_source])
        put("risk.status", [risk_source])

    # У чата нет персональных демографии, контактов и ссылок. Возврат должен
    # быть до создания источников пола/возраста/занятости/мест: даже пустая
    # ссылка «сообщения, по которым определён возраст» была бы ложным
    # утверждением о применимости стадии. Риск остаётся агрегатом сообщений.
    if meta.get("scope") == "chat":
        summary_keys = ["communication.sentiment", "activity", "interests.0", "interests.1", "interests.2"]
        summary_keys.extend(f"risk.{item.get('category')}" for item in risk_categories)
        discovery_summary_refs: list[dict] = []
        if discovery_enabled and discovery.get("status") in {"completed", "partial"}:
            # В сводке достаточно области сканирования: полный список кандидатов
            # открывается в разделе риска и не должен дублировать сотни ссылок.
            discovery_summary_refs = [
                source for source in result.get("risk.discovery", [])
                if source.get("kind") == "conversation"
            ][:1]
        if risk_status != "completed":
            summary_keys.append("risk")
        summary_refs = [source for key in summary_keys for source in result.get(key, [])]
        put("summary", _unique_sources([conversation] + summary_refs + discovery_summary_refs))
        return result

    demographics = profile.get("demographics") or {}
    gender_debug = demographics.get("genderDebug") or {}
    gender_quotes = _quotes(gender_debug.get("explicitMatches"))
    for form in gender_debug.get("forms") or []:
        clause = str((form or {}).get("clause") or "")
        gender_quotes.extend(part for part in clause.split("\n") if part.strip())
    put("demographics.gender", registry.resolve(gender_quotes, fallback_label="Сообщения, по которым определён род"))
    age_debug = demographics.get("ageDebug") or {}
    age_quotes = _quotes(age_debug.get("eventsSignals")) + _quotes(age_debug.get("llmQuote"))
    if not age_quotes:
        age_quotes = [match.group(0) for text in messages if (match := re.search(r"\b(?:мне|мног\s+)?\d{1,3}\s*(?:лет|год|года)\b", text, re.IGNORECASE))]
    if age_debug.get("source") == "birthday":
        put("demographics.age", [ReportSource(kind="profile", field="personal_information.birthday", label="Дата рождения из информации об аккаунте", quote=str(((profile_history or {}).get("fields") or {}).get("birthday", ""))).model_dump(exclude_none=True)])
    else:
        put("demographics.age", registry.resolve(age_quotes, fallback_label="Сообщения, по которым оценён возраст"))
    put("demographics.occupation", registry.resolve(demographics.get("occupationEvidence"), fallback_label="Сообщения самоуказания занятости"))
    put("demographics.genderConsistency", registry.resolve((demographics.get("genderConsistency") or {}).get("quote"), fallback_label="Сообщения проверки согласованности рода"))
    put(
        "profileHistory",
        [ReportSource(
            kind="profile",
            field="profileHistory",
            label="История профиля из экспорта Telegram",
        ).model_dump(exclude_none=True)],
    )

    location = profile.get("location") or {}
    location_quotes = _quotes(location.get("evidence"))
    for item in location.get("locations") or []:
        location_quotes.extend(_quotes((item or {}).get("evidence")))
    put("demographics.locations", registry.resolve(location_quotes, fallback_label="Сообщения с упоминаниями мест"))
    for index, item in enumerate(location.get("locations") or []):
        put(f"location.{index}", registry.resolve((item or {}).get("evidence"), fallback_label=f"Сообщения о месте «{item.get('name') or ''}»"))
    put("location.timezone", _unique_sources(result.get("demographics.locations", []) + result["activity"]))

    identifiers = profile.get("identifiers") or {}
    for group in ("phones", "emails", "addresses", "socials", "messengers", "links"):
        items = identifiers.get(group) or []
        group_refs: list[dict] = []
        for index, item in enumerate(items):
            refs = registry.resolve(item.get("examples"), fallback_label=f"Сообщения с значением «{item.get('value') or ''}»")
            put(f"identifiers.{group}.{index}", refs)
            group_refs.extend(refs)
        put(f"identifiers.{group}", _unique_sources(group_refs) or [registry.aggregate(label=f"Все сообщения проверки: {group}", filters={"method": "identifiers-v1", "excludeForwarded": True})])
    put("identifiers", [registry.aggregate(label="Сообщения проверки контактов и ссылок", filters={"method": "identifiers-v1", "excludeForwarded": True})])

    links = profile.get("links") or {}
    for index, item in enumerate(links.get("resources") or []):
        quotes = _quotes(item.get("quotes")) + _quotes(item.get("examples"))
        refs = registry.resolve(quotes, fallback_label=f"Сообщения со ссылкой на «{item.get('name') or item.get('host') or ''}»")
        if item.get("restricted"):
            refs.append(ReportSource(kind="restricted-list", field="restrictedRecord", label="Локальная копия Республиканского списка", quote=str(item.get("restrictedRecord") or "")).model_dump(exclude_none=True))
        put(f"links.resource.{index}", refs)
    put("links", [registry.aggregate(label="Сообщения проверки ссылок", filters={"method": "link-profile-v1", "excludeForwarded": True})])
    if int(links.get("restrictedCount") or 0) > 0:
        put("links.restricted", [ReportSource(kind="restricted-list", field="restricted_sources", label="Локальная копия Республиканского списка").model_dump(exclude_none=True), registry.aggregate(label="Сообщения со ссылками для сверки", filters={"method": "restricted-sources-v1"})])

    # Отрицательный вывод контактов тоже результат проверки: для него есть
    # область сканирования. Для риска это уже сделано выше и только при
    # completed; disabled/error получают policy-источник, а не risk.empty.
    if not any(identifiers.get(group) for group in ("phones", "emails", "addresses", "socials", "messengers", "links")):
        put("identifiers.empty", result["identifiers"])
    # Сводка пересказывает несколько фактов. Её источник — не случайная
    # реплика, а объединение точных ссылок названных выводов плюс область
    # расчёта для агрегатов.
    summary_keys = [
        "demographics.gender", "demographics.age", "demographics.occupation",
        "demographics.locations", "communication.sentiment", "activity",
        "interests.0", "interests.1", "interests.2",
    ]
    summary_keys.extend(f"risk.{item.get('category')}" for item in risk_categories)
    discovery_summary_refs: list[dict] = []
    if discovery_enabled and discovery.get("status") in {"completed", "partial"}:
        # Полный список кандидатов открывается в разделе риска; в сводке
        # остаётся только область сканирования, без сотен дублирующих ссылок.
        discovery_summary_refs = [
            source for source in result.get("risk.discovery", [])
            if source.get("kind") == "conversation"
        ][:1]
    if risk_status != "completed":
        summary_keys.append("risk")
    summary_refs = [source for key in summary_keys for source in result.get(key, [])]
    put("summary", _unique_sources([conversation] + summary_refs + discovery_summary_refs))
    # LLM-сводка пересказывает те же проверенные факты, поэтому её источник —
    # объединённая область summary, а не отдельная ненайденная реплика.
    put("report.llm", result["summary"])
    return result


__all__ = ["SOURCE_SCHEMA_VERSION", "SourceRegistry", "build_report_sources"]
