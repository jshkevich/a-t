"""P1: единый импортер (multi-chat/подписки) + реестр моделей."""

from app.importer.telegram_export import (
    get_chat_list,
    get_chat_message_items,
    get_participants,
    get_subscriptions,
    get_user_messages_with_meta,
    get_user_stats,
    get_username,
    iter_chats,
    resolve_chat,
)
from app.services import model_registry as registry


def _multi():
    return {
        "chats": {
            "list": [
                {
                    "name": "Lichka", "type": "personal_chat", "id": "1",
                    "messages": [
                        {"type": "message", "from": "A", "from_id": "u1",
                         "text": "hi", "date": "2024-01-05T22:10:00"},
                        {"type": "message", "from": "A", "from_id": "u1",
                         "text": "", "photo": "f.jpg", "date": "2024-01-05T22:11:00"},
                    ],
                },
                {
                    "name": "News", "type": "public_channel", "id": "2",
                    "messages": [
                        {"type": "message", "from": "C", "from_id": "c1", "text": "n1"},
                        {"type": "message", "from": "C", "from_id": "c1", "text": "n2"},
                        {"type": "message", "from": "C", "from_id": "c1", "text": "n3"},
                    ],
                },
            ]
        }
    }


def test_iter_chats_single_and_multi():
    single = {"messages": [{"type": "message", "from": "A", "from_id": "u1", "text": "hi"}]}
    assert len(iter_chats(single)) == 1
    assert len(iter_chats(_multi())) == 2
    assert iter_chats({}) == []
    assert iter_chats(None) == []


def test_source_path_survives_chat_normalization():
    raw = _multi()
    raw["chats"]["list"][0]["sourcePath"] = "Telegram Export/Chats/A/message1.json"
    assert resolve_chat(raw, 0)["sourcePath"] == "Telegram Export/Chats/A/message1.json"
    single = {"messages": [], "sourcePath": "Telegram Export/Chats/B/message2.json"}
    assert iter_chats(single)[0]["sourcePath"] == "Telegram Export/Chats/B/message2.json"


def test_resolve_chat_picks_largest_by_default():
    assert resolve_chat(_multi(), None)["name"] == "News"
    assert resolve_chat(_multi(), 0)["name"] == "Lichka"


def test_chat_list_and_subscriptions():
    chats = get_chat_list(_multi())
    assert len(chats) == 2
    subs = get_subscriptions(_multi())
    assert len(subs) == 1 and subs[0]["name"] == "News"
    assert get_subscriptions({"messages": []}) == []


def test_participants_has_media_and_dates():
    chat = resolve_chat(_multi(), 0)
    parts = get_participants(chat)
    assert len(parts) == 1
    assert parts[0]["mediaCount"] == 1
    assert parts[0]["messageCount"] == 1
    assert parts[0]["firstSeen"].startswith("2024-01-05")


def test_user_stats_counts():
    chat = resolve_chat(_multi(), 0)
    stats = get_user_stats(chat, "u1")
    assert stats["textMessages"] == 1
    assert stats["mediaMessages"] == 1
    assert stats["datedMessages"] == 2
    assert stats["firstDate"].startswith("2024-01-05")


def test_chat_items_keep_identity_and_split_text_from_activity():
    chat = {"messages": [
        {"id": 10, "type": "message", "from": "A", "from_id": "u1", "date": "2026-11-24T10:00:00+03:00", "text": "своё сообщение"},
        {"id": 11, "type": "service", "action": "pin_message", "date": "2026-11-24T10:01:00+03:00"},
        {"id": 12, "type": "message", "from": "B", "from_id": "u2", "date": "2026-11-24T10:02:00+03:00", "text": "переслка", "forwarded_from": {"from": "C"}},
        {"id": 13, "type": "message", "from": "B", "from_id": "u2", "date": "2026-11-24T10:03:00+03:00", "photo": "photos/a.jpg"},
        {"id": 14, "type": "message", "date": "2026-11-24T10:04:00+03:00", "text": "без автора"},
    ]}
    text_items = get_chat_message_items(chat, text_only=True, exclude_forwarded=True)
    activity_items = get_chat_message_items(chat)
    assert [item["messageId"] for item in text_items] == [10, 14]
    assert [item["messageIndex"] for item in text_items] == [0, 4]
    assert text_items[0]["rawDate"].endswith("+03:00")
    assert text_items[0]["authorId"] == "u1"
    assert text_items[1]["author"] == "Без автора"
    assert len(activity_items) == 4
    assert any(item["messageId"] == 12 and item["forwarded"] for item in activity_items)
    assert any(item["messageId"] == 13 and item["hasMedia"] and not item["hasText"] for item in activity_items)
    user_items = get_user_messages_with_meta(chat, "u1")
    assert [item["messageId"] for item in user_items] == [10]


def test_registry_model_names_from_config():
    from app.config import settings

    assert settings.laya_model_name
    assert settings.embedding_model_name
    assert settings.emotion_model_name
    assert settings.spacy_model_name


def test_single_embedding_model_for_search_and_risk():
    """Одна embedding-модель на поиск, интересы и риск — инвариант.

    Пока стояли две (granite для поиска + gemma для риска), это были два
    разных пространства векторов и двойная плата памятью. Совпадение имён
    здесь проверяется как контракт, а не как случайность конфига.
    """
    from app.config import settings

    assert settings.risk_embed_model_name == settings.embedding_model_name
    assert settings.embedding_query_prompt.endswith("| query: ")
    assert settings.embedding_document_prompt.startswith("title: ")
    assert settings.embedding_cluster_prompt.startswith("task: ")


def test_registry_unknown_model_raises():
    try:
        registry.get_model("nope")
    except KeyError:
        return
    raise AssertionError("expected KeyError")


def test_embedding_model_loading_is_thread_safe(monkeypatch):
    """Прогрев и первый запрос не грузят одну модель дважды.

    Регрессия: две нити видели None и одновременно строили
    SentenceTransformer; accelerate оставлял веса на meta-тензорах, и
    загрузка падала с «Cannot copy out of meta tensor; no data!».

    Проверяются обе точки входа сразу: поиск/интересы зовут
    `get_embedding_model`, слой риска — `get_risk_embed`, и по умолчанию это
    один и тот же чекпоинт, то есть один инстанс на всех.
    """
    import threading
    import time

    calls: list[int] = []

    class FakeModel:
        def __init__(self, *args, **kwargs):
            calls.append(1)
            time.sleep(0.15)
            self.max_seq_length = 0

    registry.reset_models()
    monkeypatch.setitem(registry._MODELS, "embedding", None)
    monkeypatch.setitem(registry._MODELS, "risk_embed", None)
    # С 2026-11-07 gemma2 грузится через TextEmbedder, а не через
    # SentenceTransformer; проверяем замок реестра на уровне загрузчика.
    monkeypatch.setattr(
        registry, "_load_sentence_transformer", lambda name, seq, **kwargs: FakeModel()
    )

    results: list[object] = []
    barrier = threading.Barrier(4)

    def load(callable_):
        barrier.wait()
        results.append(callable_())

    threads = [
        threading.Thread(target=load, args=(registry.get_embedding_model,)),
        threading.Thread(target=load, args=(registry.get_risk_embed,)),
        threading.Thread(target=load, args=(registry.get_embedding_model,)),
        threading.Thread(target=load, args=(registry.get_risk_embed,)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    try:
        assert len(calls) == 1
        assert len(results) == 4
        assert all(item is results[0] for item in results)
    finally:
        registry.reset_models()


def test_model_registry_keeps_cpu_and_gpu_variants_separate(monkeypatch):
    from app.services import runtime

    class FakeModel:
        supports_media = False

        def __init__(self):
            self.device = runtime.device()

    monkeypatch.setattr(runtime, "cuda_available", lambda: True)
    monkeypatch.setattr(runtime.settings, "embedding_modalities", "auto")
    monkeypatch.setattr(registry, "_load_sentence_transformer", lambda name, seq, **kwargs: FakeModel())
    registry.reset_models()
    try:
        with runtime.compute_scope("cpu"):
            cpu_model = registry.get_embedding_model()
            assert cpu_model.device == "cpu"
        with runtime.compute_scope("cuda"):
            gpu_model = registry.get_embedding_model()
            assert gpu_model.device == "cuda"
        assert cpu_model is not gpu_model
        with runtime.compute_scope("cpu"):
            assert registry.get_embedding_model() is cpu_model
            assert registry.release_role("embedding") is True
        with runtime.compute_scope("cuda"):
            assert registry.get_embedding_model() is gpu_model
    finally:
        registry.reset_models()

def test_participants_fall_back_to_display_name_without_from_id():
    chat = {"messages": [
        {"id": 1, "type": "message", "from": "Иван", "date": "2026-11-24T10:00:00", "text": "раз"},
        {"id": 2, "type": "message", "from": "  иван ", "date": "2026-11-24T10:01:00", "text": "два"},
        {"id": 3, "type": "message", "from": "Мария", "date": "2026-11-24T10:02:00", "text": "ответ"},
        {"id": 4, "type": "message", "date": "2026-11-24T10:03:00", "text": "без автора"},
    ]}
    parts = get_participants(chat)
    assert [(p["id"], p["name"], p["messageCount"]) for p in parts] == [
        ("name:иван", "Иван", 2),
        ("name:мария", "Мария", 1),
    ]
    items = get_user_messages_with_meta(chat, "name:иван")
    assert [item["messageId"] for item in items] == [1, 2]
    assert get_username(chat, "name:иван") == "Иван"
    assert get_user_stats(chat, "name:иван")["textMessages"] == 2
