"""Модуль текстового отчёта (P0).

Строит интерпретируемый отчёт: краткая сводка и детали профиля.
Текст цитат и report-level дисклеймер в отчёт не выводятся: доказательства
остаются в API и `reportSources`, а методологические ограничения — в README.

Экспорт в файлы (DOCX/PDF) — `services/report_export.py`.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

LOW_DATA_THRESHOLD = 30


def _risk_unavailable_reason(meta: dict) -> str:
    """Короткая причина, почему пустой список риска не является результатом."""
    status = str(meta.get("riskStatus") or "completed")
    if status == "disabled":
        return "не выполнялась: отключена настройками"
    if status == "error":
        return "не завершилась из-за ошибки"
    return ""


def _pct_conf(conf: float) -> str:
    try:
        return f"{round(max(0.0, min(float(conf), 1.0)) * 100)}%"
    except (TypeError, ValueError):
        return "0%"


def tonality_percentages(tonality: dict) -> dict[str, int] | None:
    """Количества сообщений → проценты с суммой ровно 100.

    В API `positive/neutral/negative` остаются количествами. В отчёте и
    документах это доли, иначе «21 / 123 / 6» ошибочно подписывались как
    проценты. Округление крупнейшей остаткой не теряет один процент.
    """
    keys = ("positive", "neutral", "negative")
    try:
        counts = [max(0, int(tonality.get(key) or 0)) for key in keys]
    except (TypeError, ValueError):
        return None
    total = sum(counts)
    if total <= 0:
        return None
    raw = [count * 100 / total for count in counts]
    values = [int(value) for value in raw]
    remainder = 100 - sum(values)
    order = sorted(range(3), key=lambda index: (raw[index] - values[index], counts[index]), reverse=True)
    for index in order[:remainder]:
        values[index] += 1
    return dict(zip(keys, values))


def _build_chat_report(profile: dict, total: int) -> dict:
    """Агрегатный отчёт переписки без персональных вердиктов."""
    username = str(profile.get("username") or "Чат")
    topics = [item for item in (profile.get("topicsAndInterests") or []) if float(item.get("confidence", 0) or 0) > 0][:5]
    nlp = profile.get("nlpAnalysis") or {}
    sentiment = nlp.get("sentiment") or {}
    tonality = nlp.get("tonality") or sentiment
    activity = profile.get("activity") or {}
    meta = profile.get("meta") or {}
    tone = str(sentiment.get("label") or "не определена")
    tone_pct = tonality_percentages(tonality)
    tone_distribution = (
        f"позитив {tone_pct['positive']}%, нейтрально {tone_pct['neutral']}%, "
        f"негатив {tone_pct['negative']}%"
        if tone_pct else "не определена"
    )
    topics_txt = ", ".join(f"«{item.get('name')}» ({_pct_conf(item.get('confidence', 0))})" for item in topics) or "ярко выраженных тем не найдено"
    risk_items = [item for item in (profile.get("riskCategories") or []) if float(item.get("confidence", 0) or 0) > 0][:7]
    risk_status = str(meta.get("riskStatus") or "completed")
    risk_reason = _risk_unavailable_reason(meta)
    discovery = profile.get("riskDiscovery") or {}
    discovery_hits = (
        (discovery.get("hits") or [])
        if discovery.get("status") in {"completed", "partial"}
        else []
    )
    if discovery_hits:
        category_counts: dict[str, int] = {}
        for hit in discovery_hits:
            category = str(hit.get("name") or hit.get("category") or "категория")
            category_counts[category] = category_counts.get(category, 0) + 1
        discovery_txt = ", ".join(f"{name}: {count}" for name, count in sorted(category_counts.items(), key=lambda item: -item[1]))
        risk_detail = (
            f"Найдено сообщений-кандидатов: {len(discovery_hits)} ({discovery_txt}). "
            "Это high-recall поиск по категориям, а не вердикт об участнике."
        )
        legacy_txt = ", ".join(f"«{item.get('name') or item.get('category')}»" for item in risk_items)
        if legacy_txt:
            risk_detail += f" Дополнительный каскад подтвердил категорий: {len(risk_items)} ({legacy_txt})."
        risk_summary = f"{risk_detail} "
    elif discovery.get("status") in {"completed", "partial"}:
        risk_detail = "High-recall поиск не нашёл сообщений-кандидатов по категориям риска."
        legacy_txt = ", ".join(f"«{item.get('name') or item.get('category')}»" for item in risk_items)
        if legacy_txt:
            risk_detail += f" Дополнительный каскад подтвердил категорий: {len(risk_items)} ({legacy_txt})."
        risk_summary = f"{risk_detail} "
    elif risk_status == "completed":
        risk_txt = ", ".join(f"«{item.get('name') or item.get('category')}» ({_pct_conf(item.get('confidence', 0))})" for item in risk_items) or "подтверждённых категорий в сообщениях не выявлено"
        risk_detail = f"Категории в сообщениях чата: {risk_txt}. Это агрегатные совпадения, а не вердикт об одном участнике."
        risk_summary = f"Категории в сообщениях: {risk_txt}. "
    else:
        risk_detail = (
            f"Проверка категорий риска в сообщениях чата {risk_reason}. "
            "Результат отсутствует; это не означает отсутствие сигналов."
        )
        risk_summary = f"{risk_detail} "
    summary = (
        f"Чат «{username}»: проанализировано текстовых сообщений: {total}; "
        f"участников с известным ID: {meta.get('authorCount', 0)}. "
        f"Темы обсуждений: {topics_txt}. Тональность сообщений: {tone}. "
        f"{risk_summary}"
        f"Пиковые часы: {', '.join(str(hour) for hour in (activity.get('peakHours') or [])) or '—'}."
    )
    details = [
        "Персональные пол, возраст, занятость и локация не определяются: сообщения принадлежат разным авторам.",
        f"Темы обсуждений: {topics_txt}.",
        f"Тональность сообщений: {tone_distribution}.",
        "Ключевые слова: " + (", ".join(str(item.get("keyword") or "") for item in (nlp.get("keywords") or [])[:10]) or "—"),
        "Речевые паттерны: " + ("; ".join(str(item.get("pattern") or "") for item in (nlp.get("speechPatterns") or [])[:5]) or "не выявлены"),
        f"Активность чата: пик-часы {activity.get('peakHours', []) or '—'}, "
        f"пик-дни {', '.join(activity.get('peakWeekdays') or []) or '—'}; "
        f"событий с датами: {activity.get('totalWithDates', 0)}.",
        str(activity.get("timezoneNote") or "Часовой пояс чата не определяется."),
        risk_detail,
    ]
    if total < LOW_DATA_THRESHOLD:
        summary += f" Внимание: сообщений мало (<{LOW_DATA_THRESHOLD}) — все оценки ненадёжны."
    return {
        "summary": summary,
        "details": details,
        "disclaimer": "",
        "lowDataWarning": total < LOW_DATA_THRESHOLD,
        "llmSummary": None,
        "llmUsed": False,
    }


def build_report(profile: dict) -> dict:
    """Принимает dict ProfileAnalysisResponse (model_dump) -> report dict."""
    username = str(profile.get("username") or "пользователь")
    demo = profile.get("demographics") or {}
    topics = profile.get("topicsAndInterests") or []
    nlp = profile.get("nlpAnalysis") or {}
    tonality = nlp.get("tonality") or {}
    tone_pct = tonality_percentages(tonality)
    emotions = nlp.get("emotions") or []
    keywords = nlp.get("keywords") or []
    patterns = nlp.get("speechPatterns") or []
    meta = profile.get("meta") or {}
    activity = profile.get("activity") or {}
    location = profile.get("location") or {}
    risks = profile.get("riskCategories") or []
    total = int(meta.get("processedMessages") or 0)
    if meta.get("scope") == "chat":
        return _build_chat_report(profile, total)

    top_interests = [t for t in topics if float(t.get("confidence", 0) or 0) > 0][:3]
    interests_txt = (
        ", ".join(f"«{t.get('name')}» ({_pct_conf(t.get('confidence', 0))})" for t in top_interests)
        or "явно выраженные интересы не обнаружены"
    )
    # Интересы по умолчанию не считаются: пустой блок не должен занимать
    # место в сводке. Фраза появляется только когда интересы включены.
    interests_part = f"Интересы: {interests_txt}. " if top_interests else ""
    sentiment = nlp.get("sentiment") or {}
    sentiment_txt = ""
    sentiment_label = str(sentiment.get("label") or "").strip()
    if sentiment and sentiment_label and sentiment_label != "Не определена":
        profanity = int((sentiment.get("profanity") or {}).get("messages") or 0)
        sentiment_txt = (
            f" Индекс тональности {float(sentiment.get('score') or 0):+.2f}."
        )
        if profanity:
            sentiment_txt += f" Мат в {profanity} сообщ."
    dom_tone = "нейтральная"
    try:
        dom_tone = max(
            [("позитивная", int(tonality.get("positive", 0))),
             ("нейтральная", int(tonality.get("neutral", 0))),
             ("негативная", int(tonality.get("negative", 0)))],
            key=lambda x: x[1],
        )[0]
    except (ValueError, TypeError):
        pass
    # Эмоции как блок профиля отключены (EMOTIONS_ENABLED=0). Даже когда
    # список эмоций приходит из старого вызова, «доминирующая эмоция» не
    # дописывается к стилю: это ровно тот блок, от которого отказались, и он
    # противоречил тексту «эмоции не выводятся».

    chrono = str(activity.get("chronotype") or "не определён")
    window = str(activity.get("activeWindow") or "—")
    loc_val = str(location.get("value") or "Не определено")
    loc_conf = _pct_conf(location.get("confidence", 0))

    low_data = total < LOW_DATA_THRESHOLD
    risk_status = str(meta.get("riskStatus") or "completed")
    risk_reason = _risk_unavailable_reason(meta)
    discovery = profile.get("riskDiscovery") or {}
    discovery_hits = (
        (discovery.get("hits") or [])
        if discovery.get("status") in {"completed", "partial"}
        else []
    )
    if discovery_hits:
        category_counts: dict[str, int] = {}
        for hit in discovery_hits:
            category = str(hit.get("name") or hit.get("category") or "категория")
            category_counts[category] = category_counts.get(category, 0) + 1
        discovery_txt = ", ".join(
            f"{name}: {count}"
            for name, count in sorted(category_counts.items(), key=lambda item: -item[1])
        )
        risk_detail = (
            f"Найдено сообщений-кандидатов: {len(discovery_hits)} ({discovery_txt}). "
            "Это high-recall поиск по категориям, а не вывод об участии автора."
        )
        legacy_txt = ", ".join(
            f"«{r.get('name')}» ({_pct_conf(r.get('confidence', 0))})" for r in risks
        )
        if legacy_txt:
            risk_detail += f" Дополнительный каскад подтвердил категорий: {len(risks)} ({legacy_txt})."
        risk_summary = f"{risk_detail} "
    elif discovery.get("status") in {"completed", "partial"}:
        risk_detail = "High-recall поиск не нашёл сообщений-кандидатов по категориям риска."
        legacy_txt = ", ".join(
            f"«{r.get('name')}» ({_pct_conf(r.get('confidence', 0))})" for r in risks
        )
        if legacy_txt:
            risk_detail += f" Дополнительный каскад подтвердил категорий: {len(risks)} ({legacy_txt})."
        risk_summary = f"{risk_detail} "
    elif risk_status == "completed":
        risk_txt = (
            ", ".join(
                f"«{r.get('name')}» ({_pct_conf(r.get('confidence', 0))})" for r in risks
            )
            if risks
            else "категории риска не выявлены"
        )
        risk_detail = (
            "Категории риска: "
            + "; ".join(
                f"{r.get('name')} — {_pct_conf(r.get('confidence', 0))}"
                + (f" (упоминаний: {r.get('mentions', 0)})" if r.get("mentions") else "")
                for r in risks
            )
            + ". Оценка вероятностная, по источникам; не является основанием для выводов."
            if risks
            else "Категории риска: явных сигналов не обнаружено."
        )
        risk_summary = f"Категории риска: {risk_txt}. "
    else:
        risk_detail = (
            f"Проверка категорий риска {risk_reason}. "
            "Результат отсутствует; это не означает отсутствие сигналов."
        )
        risk_summary = f"{risk_detail} "
    link_block = profile.get("links") or {}
    link_txt = ""
    if link_block.get("total"):
        link_txt = (
            f"Ссылки: {link_block.get('total')} в "
            f"{link_block.get('resourcesTotal')} ресурсах"
        )
        if link_block.get("restrictedCount"):
            link_txt += (
                f", из них {link_block.get('restrictedCount')} — на материалы "
                "Республиканского списка"
            )
        link_txt += ". "
    summary = (
        f"Пользователь {username}: проанализировано сообщений: {total}. "
        f"{interests_part}"
        f"Тональность преимущественно {dom_tone}.{sentiment_txt} "
        f"Активность: {chrono}, окно {window}. "
        f"Местоположение: {loc_val} (уверенность {loc_conf}). "
        f"{risk_summary}"
        f"{link_txt}"
        f"Пол/возраст: {demo.get('gender', '—')} / {demo.get('age', '—')}; "
        f"занятость: {demo.get('occupation', '—')}."
    )
    if low_data:
        summary += (
            f" Внимание: сообщений мало (<{LOW_DATA_THRESHOLD}) — "
            "все оценки ненадёжны."
        )

    identifiers = profile.get("identifiers") or {}
    links = profile.get("links") or {}
    id_parts = [
        f"{label} — {len(identifiers.get(key) or [])}"
        for label, key in (
            ("телефоны", "phones"),
            ("email", "emails"),
            ("адреса", "addresses"),
            ("соцсети", "socials"),
            ("мессенджеры", "messengers"),
            ("ссылки", "links"),
        )
        if identifiers.get(key)
    ]
    details = [
        f"Пол: {demo.get('gender', '—')} (уверенность {_pct_conf(demo.get('genderConfidence', 0))}); "
        f"возраст: {demo.get('age', '—')} (уверенность {_pct_conf(demo.get('ageConfidence', 0))}); "
        f"занятость: {demo.get('occupation', '—')} "
        f"(уверенность {_pct_conf(demo.get('occupationConfidence', 0))}).",
        (
            f"Тональность: позитив {tone_pct['positive']}%, нейтрально {tone_pct['neutral']}%, "
            f"негатив {tone_pct['negative']}% (уверенность {_pct_conf(tonality.get('confidence', 0))})."
            if tone_pct else "Тональность: не определена."
        ),
        "Ключевые слова: "
        + (", ".join(k.get("keyword", "") for k in keywords[:10]) or "—"),
        "Паттерны речи: "
        + ("; ".join(p.get("pattern", "") for p in patterns[:5]) or "не выявлены"),
        f"Активность: пик-часы {activity.get('peakHours', []) or '—'}, "
        f"пик-дни {', '.join(activity.get('peakWeekdays', []) or []) or '—'}; "
        f"сообщений с датами: {activity.get('totalWithDates', 0)}.",
        f"Местоположение: {loc_val}."
        + (f" {location.get('timezoneNote')}" if location.get("timezoneNote") else ""),
        f"Стиль общения: {nlp.get('communicationStyle', '—')} "
        f"(уверенность {_pct_conf(nlp.get('communicationStyleConfidence', 0))}).",
        "Контакты и ссылки: "
        + (", ".join(id_parts) if id_parts else "в сообщениях автора не найдены"),
    ]

    if links.get("total"):
        link_line = (
            f"Ссылки: {links.get('total')} в {links.get('resourcesTotal')} ресурсах"
        )
        kinds = links.get("kinds") or []
        if kinds:
            link_line += "; типы: " + ", ".join(
                f"{item.get('label')} ({item.get('count')})" for item in kinds[:4]
            )
        topics = links.get("topics") or []
        if topics:
            link_line += "; темы: " + ", ".join(
                f"{item.get('name')} ({item.get('count')})" for item in topics[:4]
            )
        if links.get("restrictedCount"):
            names = ", ".join(links.get("restrictedResources") or [])
            link_line += (
                f"; из Республиканского списка: {links.get('restrictedCount')}"
                + (f" ({names})" if names else "")
            )
        details.append(link_line + ".")
    else:
        details.append("Ссылки: в сообщениях автора не найдены.")
    found_locations = location.get("locations") or []
    if len(found_locations) > 1:
        details.append(
            "Найденные места: "
            + "; ".join(
                f"{item.get('name')} ({_pct_conf(item.get('confidence', 0))})"
                for item in found_locations[:5]
            )
            + "."
        )
    consistency = demo.get("genderConsistency") or {}
    if consistency.get("mismatch"):
        source = str(consistency.get("source") or "morphology")
        lead = (
            "LLM видит намеренную смену рода"
            if source == "llm"
            else "в речи автора есть формы противоположного рода"
        )
        note = str(consistency.get("note") or "").strip()
        details.append(
            f"Согласованность рода: {lead} "
            f"({_pct_conf(consistency.get('confidence', 0))})"
            + (f". {note}" if note else "")
            + " Вердикт пола оставлен по морфологии, уверенность снижена."
        )
    history = profile.get("profileHistory") or {}
    if history.get("available"):
        parts = []
        if history.get("avatarCount"):
            parts.append(
                f"история аватарок: {history.get('avatarCount')}"
                + (
                    f" ({history.get('avatarFirstDate')}–{history.get('avatarLastDate')})"
                    if history.get("avatarFirstDate")
                    else ""
                )
            )
        if history.get("usernames"):
            parts.append(f"смен username: {len(history.get('usernames') or [])}")
        fields = history.get("fields") or {}
        if fields.get("birthday"):
            # Сам возраст в отчёте уже есть (demographics.age). Значение даты
            # рождения — ПДн: в файл оно не попадает, иначе DOCX/PDF с
            # профилем оказывается документом с персональными данными.
            parts.append("дата рождения указана в профиле (значение не выводится)")
        if parts:
            details.append("История профиля: " + "; ".join(parts) + ".")
    else:
        details.append(
            "История профиля: в экспорте нет раздела «Информация об аккаунте»."
        )
    details.append(risk_detail)

    return {
        "summary": summary,
        "details": details,
        "disclaimer": "",
        "lowDataWarning": low_data,
        "llmSummary": None,
        "llmUsed": False,
    }


def attach_llm_summary(profile: dict) -> dict:
    """Обогатить profile-dict LLM-сводкой (no-op при выключенном LLM).

    Вызывать в фоновом потоке (блокирует на время генерации).
    Мутирует и возвращает тот же dict.
    """
    from app.services.llm import generate_profile_summary

    if (profile.get("meta") or {}).get("scope") == "chat":
        return profile
    try:
        text = generate_profile_summary(profile)
    except Exception:
        logger.exception("LLM attach failed")
        text = None
    report = profile.get("report") or {}
    if text:
        report["llmSummary"] = text
        report["llmUsed"] = True
    profile["report"] = report
    return profile
