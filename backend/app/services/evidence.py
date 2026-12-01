"""Evidence-pipeline для интересов/занятости: кандидаты + цитаты + QA-контекст.

Решения принимает только Laya (services/laya_decide); здесь — сборка
сигнала: keywords, embedding-ранжирование, keyword-match, цитаты.

Контекст мемоизируется на один запрос (services/perf.memo_get): его
запрашивают и interests.py, и occupation.py, а внутри он сам тянет
_extract_keywords, match_interests и embedding-ранжирование.
"""

from __future__ import annotations

import logging

from app.interests import match_interests
from app.services.keywords import _extract_frequent_keywords, _extract_keywords
from app.services.perf import memo_get, stage
from app.services.taxonomy import _build_profile_embedding_text, _rank_taxonomy
from app.services.text_utils import _clamp_confidence

logger = logging.getLogger(__name__)


def _find_evidence_messages(messages: list[str], terms: list[str], limit: int = 3) -> list[str]:
    normalized_terms = [term.lower() for term in terms if term and len(term) > 2]
    if not normalized_terms:
        return []

    evidence = []
    for message in reversed(messages):
        text = str(message).strip()
        text_lower = text.lower()
        if any(term in text_lower for term in normalized_terms):
            evidence.append(text[:220])
        if len(evidence) >= limit:
            break
    return list(reversed(evidence))


def _select_qa_source_messages(messages: list[str], terms: list[str], limit: int = 18) -> list[str]:
    normalized_terms = [term.lower() for term in terms if term and len(term) > 2]
    selected: list[str] = []
    seen = set()

    for message in reversed(messages):
        text = str(message).strip()
        if not text or text in seen:
            continue
        text_lower = text.lower()
        if normalized_terms and any(term in text_lower for term in normalized_terms):
            selected.append(text[:260])
            seen.add(text)
        if len(selected) >= limit:
            break

    if len(selected) < min(6, limit):
        for message in reversed(messages):
            text = str(message).strip()
            if not text or text in seen:
                continue
            selected.append(text[:260])
            seen.add(text)
            if len(selected) >= limit:
                break

    return list(reversed(selected))


def _signal_context_key(messages: list, processed_messages: list[list[str]]) -> tuple:
    """Дешёвый O(1)-отпечаток входа: ловит подмену сообщений внутри scope."""
    first = messages[0] if messages else None
    last = messages[-1] if messages else None
    return (len(messages or []), len(processed_messages or []), str(first), str(last))


def _build_profile_signal_context(messages: list, processed_messages: list[list[str]]) -> dict:
    key = _signal_context_key(messages, processed_messages)
    return memo_get(key, lambda: _compute_signal_context(messages, processed_messages))


def _compute_signal_context(messages: list, processed_messages: list[list[str]]) -> dict:
    with stage("evidence"):
        return _build_signal_context_unmemoized(messages, processed_messages)


def _build_signal_context_unmemoized(messages: list, processed_messages: list[list[str]]) -> dict:
    from app.services.laya_decide import message_text

    # Нормализация: keyword/evidence-пути работают с плоским текстом,
    # а в "messages" кладутся оригиналы (с датой/автором для разметки чанков).
    flat = [message_text(m) for m in (messages or [])]
    flat = [t for t in flat if t]
    with stage("evidence.keywords"):
        keyword_scores = _extract_keywords(processed_messages)
    keywords = [item["keyword"] for item in keyword_scores if item.get("confidence", 0.0) > 0]
    frequent_keywords = _extract_frequent_keywords(processed_messages)
    full_text = " ".join(flat)
    dictionary_text = " ".join([full_text, " ".join(keywords), " ".join(frequent_keywords)])
    qa_source_messages = _select_qa_source_messages(flat, [*keywords, *frequent_keywords])

    profile_stub = {
        "keywords": keywords,
        "frequent_keywords": frequent_keywords,
        "qa_source_messages": qa_source_messages,
    }
    profile_text = _build_profile_embedding_text(profile_stub)
    with stage("evidence.embeddings"):
        embedding_interests = _rank_taxonomy("interest", profile_text, top_n=12)
    with stage("evidence.keyword_match"):
        interest_matches = match_interests(dictionary_text, top_n=10)

    interest_candidates_by_name: dict[str, dict] = {}
    for item in embedding_interests:
        evidence = _find_evidence_messages(flat, [item["name"], *keywords, *frequent_keywords])
        confidence = _clamp_confidence(item["confidence"])
        if evidence:
            confidence = _clamp_confidence(confidence + 0.04)
        interest_candidates_by_name[item["name"].lower()] = {
            "name": item["name"],
            "confidence": confidence,
            "embeddingScore": round(float(item.get("similarity", 0.0)), 4),
            "keywordScore": 0.0,
            "evidence": evidence,
        }

    for item in interest_matches:
        terms = [str(item["name"]), *keywords, *frequent_keywords]
        evidence = _find_evidence_messages(flat, terms)
        keyword_score = _clamp_confidence(float(item.get("score", 0.0)))
        score = _clamp_confidence(0.35 + (0.45 * keyword_score))
        if evidence:
            score = _clamp_confidence(score + 0.05)
        key = str(item["name"]).lower()
        existing = interest_candidates_by_name.get(key)
        if existing:
            existing["confidence"] = _clamp_confidence(max(existing["confidence"], score) + 0.08)
            existing["keywordScore"] = keyword_score
            if not existing["evidence"]:
                existing["evidence"] = evidence
        else:
            interest_candidates_by_name[key] = {
                "name": item["name"],
                "confidence": score,
                "embeddingScore": 0.0,
                "keywordScore": keyword_score,
                "evidence": evidence,
            }

    interest_candidates = list(interest_candidates_by_name.values())
    interest_candidates.sort(key=lambda item: item["confidence"], reverse=True)

    context_lines = [
        "Ключевые слова: " + ", ".join(keywords[:16]),
        "Частые слова: " + ", ".join(frequent_keywords[:16]),
        "Кандидаты интересов:",
    ]
    for item in interest_candidates[:8]:
        evidence = " | ".join(item["evidence"]) if item["evidence"] else "нет цитат"
        context_lines.append(f"- {item['name']} confidence={item['confidence']:.2f}; цитаты: {evidence}")

    context_lines.append("Сообщения-источники для QA:")
    for idx, message in enumerate(qa_source_messages, start=1):
        context_lines.append(f"{idx}. {message}")

    return {
        "keyword_scores": keyword_scores,
        "keywords": keywords,
        "frequent_keywords": frequent_keywords,
        "interests": interest_candidates,
        "keyword_matches": interest_matches,
        "qa_source_messages": qa_source_messages,
        "profile_text": profile_text,
        "context": "\n".join(context_lines)[:5000],
        # Плоские тексты для цитат (interest_embed.citations_for и Laya-путь).
        "flat_messages": flat,
        # Сырые сообщения для full-прохода Laya по всей истории (чанки).
        # Оригиналы (dict с датой/автором сохраняются для разметки чанков).
        "messages": [m for m in (messages or []) if message_text(m)],
    }
