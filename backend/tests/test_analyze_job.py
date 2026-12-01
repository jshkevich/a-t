"""Фоновая задача анализа: прогресс виден, event loop не блокируется.

Регрессия, которую эти тесты держат:

1. `/telegram/analyze` считался прямо в обработчике, то есть в event loop.
   Пока шёл расчёт (десятки секунд), всё приложение не отвечало: ни
   `/health`, ни список участников, ни проверка кэша. Теперь расчёт идёт в
   рабочем потоке, и остальные запросы обслуживаются параллельно.
2. Клиент не видел, на какой стадии расчёт: одна строка «считаем» на все
   несколько минут. Задача отдаёт стадию, процент и время.
"""

import ast
import base64
import io
import time
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api import routes
from app.main import app
from app.schemas import (
    AnalysisMeta,
    Demographics,
    NlpAnalysis,
    ProfileAnalysisResponse,
    Tonality,
)
from app.services import jobs


def _chat(texts: list[str]) -> dict:
    return {
        "messages": [
            {
                "id": index,
                "type": "message",
                "from": "Alex",
                "from_id": "user1",
                "date": f"2026-10-20T10:{index:02d}:00",
                "text": text,
            }
            for index, text in enumerate(texts)
        ]
    }


def _payload(texts: list[str], use_cache: bool = False) -> dict:
    return {
        "chat": _chat(texts),
        "userId": "user1",
        "username": "Alex",
        "useCache": use_cache,
    }


def _fake_profile(username: str = "Alex") -> ProfileAnalysisResponse:
    return ProfileAnalysisResponse(
        username=username,
        demographics=Demographics(
            age="Молодой (18-25)",
            gender="Мужской",
            occupation="Не определена",
        ),
        topicsAndInterests=[],
        nlpAnalysis=NlpAnalysis(
            tonality=Tonality(positive=50, neutral=40, negative=10),
            emotions=[],
            communicationStyle="Нейтральный стиль общения.",
            speechPatterns=[],
            keywords=[],
        ),
        meta=AnalysisMeta(
            usedCache=False,
            processedMessages=3,
            messagesUsedForPatterns=3,
            messagesUsedForInterests=3,
            sentimentSampleSize=3,
        ),
    )


@pytest.fixture(autouse=True)
def _no_llm(monkeypatch):
    """LLM-сводка не должна грузить Qwen3 в тестах задачи.

    Прогрев моделей на старте тоже выключаем: `with TestClient` поднимает
    lifespan, а фоновый прогрев тянет эмбеддинги и эмоции — тестам задачи
    нужен только HTTP-слой.
    """
    from app.config import settings

    monkeypatch.setattr(settings, "warmup_models_on_startup", False)

    async def passthrough(profile):
        return profile

    monkeypatch.setattr(routes, "_with_llm_summary", passthrough)


def test_progress_weights_cover_every_emitted_top_level_stage():
    """Стадии analysis.py не должны оставаться без веса и подписи.

    Проверяем исходник, а не список в тесте: новая `with stage(...)` сразу
    сломает этот тест и попадёт в шкалу прогресса. Для чата персональные
    стадии не вызываются, поэтому их вес не резервируется в chat-шкале.
    """
    source = Path(__file__).resolve().parents[1] / "app" / "services" / "analysis.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    analyze = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "analyze_profile"
    )
    emitted = {
        node.args[0].value
        for node in ast.walk(analyze)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "stage"
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
    }
    chat_personal_stages = {
        "demographics", "occupation", "location", "profile.llm", "timezone",
        "identifiers", "links", "style",
    }

    assert emitted <= jobs.STAGE_WEIGHTS.keys()
    assert emitted - chat_personal_stages <= jobs.CHAT_STAGE_WEIGHTS.keys()
    for weights in (jobs.STAGE_WEIGHTS, jobs.CHAT_STAGE_WEIGHTS):
        assert sum(weights.values()) == 100
        assert all(weight > 0 for weight in weights.values())
        assert all(jobs.STAGE_LABELS.get(name) for name in weights)
    assert jobs.STAGE_WEIGHTS["interests"] > 0
    assert jobs.CHAT_STAGE_WEIGHTS["risk"] >= 25


def test_chat_job_uses_only_aggregate_stages():
    job = jobs.create_job(scope="chat")
    assert job.snapshot()["scope"] == "chat"
    job.on_stage("demographics", "start")
    assert job.snapshot()["stage"] == ""
    job.on_stage("interests", "start")
    assert job.snapshot()["stageLabel"] == "Ищем темы обсуждений"
    job.on_stage("interests", "end")
    assert job.snapshot()["progress"] > 0
    job.on_stage("risk", "start")
    assert job.snapshot()["stageLabel"] == "Проверяем категории риска"


def test_job_reports_progress_across_stages():
    """Процент растёт на весах стадий, вложенные стадии его не двигают."""
    job = jobs.AnalysisJob(id="unit")
    job.start()
    assert job.snapshot()["status"] == "running"

    seen = []
    for name in ("preprocess", "demographics", "style"):
        job.on_stage(name, "start")
        seen.append(job.snapshot()["progress"])
        job.on_stage(name, "end")
    assert seen == sorted(seen)
    assert seen[-1] > 0

    # Вложенная стадия уточняет подпись, но не процент.
    job.on_stage("risk", "start")
    before = job.snapshot()
    job.on_stage("risk.embed", "start")
    after = job.snapshot()
    assert after["progress"] == before["progress"]
    assert after["stageLabel"] != before["stageLabel"]

    # Доля внутри стадии двигает процент: длинные шаги не выглядят замершими.
    job.on_stage("risk", "progress", 0.5)
    half = job.snapshot()["progress"]
    job.on_stage("risk", "progress", 0.9)
    almost = job.snapshot()["progress"]
    assert half > before["progress"]
    assert almost > half


def test_substage_share_maps_fraction_into_parent_stage():
    """Доля вложенной стадии переводится в шкалу родительской.

    Модуль сообщает «своя доля 0..1» (эмбеддинги, GLiNER), а веса известны
    только для стадии верхнего уровня. Без карты долей обе отметки спорили бы
    за одну шкалу и процент прыгал бы назад.
    """
    job = jobs.AnalysisJob(id="unit")
    job.start()
    job.on_stage("risk", "start")
    base = job.snapshot()["progress"]

    job.on_stage("risk.embed", "progress", 1.0)
    after_embed = job.snapshot()["progress"]

    job.on_stage("risk.gliner", "progress", 0.0)
    at_gliner_start = job.snapshot()["progress"]
    job.on_stage("risk.gliner", "progress", 1.0)
    after_gliner = job.snapshot()["progress"]

    weight = jobs.STAGE_WEIGHTS["risk"]
    total = sum(jobs.STAGE_WEIGHTS.values())
    embed_high = jobs.SUBSTAGE_SHARES["risk.embed"][1]
    assert after_embed == pytest.approx(base + weight * embed_high / total, abs=0.005)
    assert at_gliner_start == after_embed
    assert after_gliner > after_embed
    assert after_gliner <= 0.99


def test_job_status_is_done_with_profile(monkeypatch):
    monkeypatch.setattr(routes, "_profile_for_request", lambda data, on_stage=None: _fake_profile())

    # `with TestClient` держит event loop живым между запросами: фоновая
    # задача иначе умирает вместе с запросом, который её создал.
    with TestClient(app) as client:
        started = client.post("/telegram/analyze-job", json=_payload(["привет", "я писал код"]))
        assert started.status_code == 200
        job_id = started.json()["jobId"]

        deadline = time.time() + 10
        body = {}
        while time.time() < deadline:
            body = client.get(f"/telegram/analyze-job/{job_id}").json()
            if body["status"] in {"done", "error"}:
                break
            time.sleep(0.05)

    assert body["status"] == "done", body
    assert body["progress"] == 1.0
    assert body["stageLabel"] == "Готово"
    assert body["profile"]["username"] == "Alex"
    assert "riskCategories" in body["profile"]
    assert body["document"]["format"] == "docx"
    payload = base64.b64decode(body["document"]["base64"])
    assert payload.startswith(b"PK")
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        assert archive.testzip() is None
        assert "word/document.xml" in archive.namelist()


def test_report_exports_use_supplied_profile_without_reanalysis(monkeypatch):
    def fail_if_called(*args, **kwargs):
        raise AssertionError("Экспорт не должен повторно анализировать чат")

    monkeypatch.setattr(routes, "_profile_for_request", fail_if_called)
    profile = _fake_profile().model_dump()
    with TestClient(app) as client:
        docx = client.post("/telegram/report.docx", json={"profile": profile})
        pdf = client.post("/telegram/report.pdf", json={"profile": profile})

    assert docx.status_code == 200, docx.text
    assert docx.content.startswith(b"PK")
    assert pdf.status_code == 200, pdf.text
    assert pdf.content.startswith(b"%PDF")


def test_job_reports_error_message(monkeypatch):
    from fastapi import HTTPException

    def boom(data, on_stage=None):
        raise HTTPException(status_code=400, detail="У пользователя нет текстовых сообщений")

    monkeypatch.setattr(routes, "_profile_for_request", boom)

    with TestClient(app) as client:
        job_id = client.post("/telegram/analyze-job", json=_payload(["привет"])).json()["jobId"]
        deadline = time.time() + 10
        body = {}
        while time.time() < deadline:
            body = client.get(f"/telegram/analyze-job/{job_id}").json()
            if body["status"] in {"done", "error"}:
                break
            time.sleep(0.05)

    assert body["status"] == "error"
    assert "нет текстовых сообщений" in body["error"]


def test_unknown_job_returns_404(client):
    response = client.get("/telegram/analyze-job/does-not-exist")
    assert response.status_code == 404
    assert "перезапускался" in response.text


def test_other_requests_are_served_while_analysis_runs(monkeypatch):
    """Пока считается профиль, сервер обязан отвечать на другие запросы.

    Раньше расчёт шёл в event loop: `/health` ждал конца анализа. Здесь
    расчёт искусственно медленный, а `/health` должен ответить сразу.
    """

    def slow_profile(data, on_stage=None):
        time.sleep(2.0)
        return _fake_profile()

    monkeypatch.setattr(routes, "_profile_for_request", slow_profile)

    with TestClient(app) as client:
        started = client.post("/telegram/analyze-job", json=_payload(["привет"]))
        assert started.status_code == 200

        started_at = time.perf_counter()
        health = client.get("/health")
        elapsed = time.perf_counter() - started_at

        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert elapsed < 1.0, f"/health ждал окончания анализа: {elapsed:.2f} с"

        # Дождаться расчёта: иначе задача останется висеть на закрытии портала.
        deadline = time.time() + 10
        while time.time() < deadline:
            if client.get(f"/telegram/analyze-job/{started.json()['jobId']}").json()["status"] == "done":
                break
            time.sleep(0.1)
