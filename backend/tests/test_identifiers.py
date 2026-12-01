"""Аналитика идентификаторов: контакты и ссылки из речи автора."""

from app.services.identifiers import extract_identifiers


def test_phone_in_any_format_is_extracted():
    result = extract_identifiers(
        [
            "звони мне +375 (29) 123-45-67",
            "или на 8 029 123 45 67",
            "городской 8 (017) 200-00-00",
        ]
    )
    values = [item["value"] for item in result["phones"]]
    assert "+375 (29) 123-45-67" in values
    assert "8 029 123 45 67" in values
    assert "8 (017) 200-00-00" in values
    assert result["total"] >= 3


def test_dates_and_money_are_not_phones():
    result = extract_identifiers(
        [
            "встретимся 05.01.2026 в 22:10",
            "потратил 1 500 000 рублей",
            "заказ №1234567890",
        ]
    )
    # Дата и сумма отсекаются по числу цифр, номер заказа — потому что это
    # голый набор цифр без кода страны и разделителей.
    assert result["phones"] == []


def test_order_and_card_numbers_are_not_phones():
    """Длинное число с разделителями — ещё не телефон."""
    result = extract_identifiers(
        [
            "номер заказа 123 456 78 90",
            "счёт 1234 5678 9012",
            "встретимся 2026-09-05 12:00",
            "цена 1 500 000 000 рублей",
        ]
    )
    assert result["phones"] == [], result["phones"]


def test_phone_with_context_is_extracted_in_local_formats():
    result = extract_identifiers(
        [
            "мой номер 29 123 45 67",
            "позвони 029 123 45 67",
            "тел. 123 456 78 90",
        ]
    )
    values = [item["value"] for item in result["phones"]]
    assert "29 123 45 67" in values
    assert "029 123 45 67" in values
    assert "123 456 78 90" in values


def test_same_phone_counted_once_per_message():
    result = extract_identifiers(["+375291234567 и ещё +375291234567"])
    phone = result["phones"][0]
    assert phone["count"] == 1
    assert phone["value"] == "+375291234567"


def test_email_is_lowercased_and_deduplicated():
    result = extract_identifiers(["пиши на Ivan.Petrov@Example.COM", "снова: ivan.petrov@example.com"])
    assert len(result["emails"]) == 1
    assert result["emails"][0]["count"] == 2
    assert result["emails"][0]["value"].lower() == "ivan.petrov@example.com"


def test_links_are_classified():
    result = extract_identifiers(
        [
            "мой профиль https://vk.com/ivan_petrov",
            "телега t.me/ivan_petrov",
            "сайт https://example.com/page.",
        ]
    )
    assert [item["value"] for item in result["socials"]] == ["https://vk.com/ivan_petrov"]
    assert [item["value"] for item in result["messengers"]] == ["t.me/ivan_petrov"]
    assert [item["value"] for item in result["links"]] == ["https://example.com/page"]


def test_bare_domain_is_a_link():
    """Голый домен без схемы в переписке пишут чаще, чем полный адрес."""
    result = extract_identifiers(["заказал на ozon.ru/product/123"])
    assert [item["value"] for item in result["links"]] == ["ozon.ru/product/123"]


def test_file_names_are_not_links():
    result = extract_identifiers(["скинь report.pdf и архив.zip, там всё"])
    assert result["links"] == []


def test_telegram_post_keeps_channel_and_post():
    result = extract_identifiers(["пост t.me/notes/15"])
    assert [item["value"] for item in result["messengers"]] == ["t.me/notes/15"]


def test_telegram_mention_needs_contact_cue():
    with_cue = extract_identifiers(["пишите мне в лс @ivan_petrov"])
    assert [item["value"] for item in with_cue["messengers"]] == ["@ivan_petrov"]

    without_cue = extract_identifiers(["передай это @ivan_petrov, он в курсе"])
    assert without_cue["messengers"] == []


def test_address_is_extracted_with_street_marker():
    result = extract_identifiers(["живу на ул. Ленина, д. 5, кв. 12", "работаю в районе Заводской"])
    values = [item["value"] for item in result["addresses"]]
    assert any("Ленина" in value for value in values)
    assert any("Заводской" in value for value in values)


def test_forwarded_messages_are_not_attributed_to_author():
    result = extract_identifiers(
        ["пиши на me@example.com", "переслано: телефон +375 29 000 00 00"],
        forwarded=[False, True],
    )
    assert result["scannedMessages"] == 1
    assert result["skippedForwarded"] == 1
    assert result["emails"]
    assert result["phones"] == []


def test_dates_of_first_and_last_mention():
    result = extract_identifiers(
        ["t.me/ivan", "привет", "t.me/ivan"],
        dates=["2026-01-02T10:00:00", "2026-01-03T10:00:00", "2026-01-05T10:00:00"],
    )
    item = result["messengers"][0]
    assert item["count"] == 2
    assert item["firstSeen"].startswith("2026-01-02")
    assert item["lastSeen"].startswith("2026-01-05")
    assert item["examples"]


def test_empty_block_when_no_contacts():
    result = extract_identifiers(["привет, как дела", "нормально, работаю"])
    assert result["total"] == 0
    assert result["phones"] == [] and result["links"] == []
