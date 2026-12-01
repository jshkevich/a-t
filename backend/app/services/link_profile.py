"""Ссылки как признак профиля: куда ведут, что за ресурс и о чём они.

Задача не «оценить безопасность ссылки», а ответить на три вопроса, которые
видны в переписке:

1. **Куда ведёт** — тип ресурса по домену: видео, новости, соцсеть,
   маркетплейс, документы, госсайт, торренты и т. д. Реестр доменов лежит
   ниже и покрывает популярные белорусские, российские и мировые площадки;
   для незнакомого домена тип — «другое», а не догадка.
2. **О чём** — тема из адреса (`/kak-lovit-rybu` → «рыба») или из самих
   сообщений, если одно и то же слово встречается минимум в двух репликах
   про этот ресурс. Одно сообщение темой не считается: «смотри
   https://…» ничего не говорит о содержании.
3. **Не из списка ли** — сверка с локальной копией Республиканского списка
   экстремистских материалов (`services/restricted_sources.py`). Это факт
   о ссылке, а не вердикт об авторе, поэтому строка отдельная и в категории
   риска не превращается.

Группировка — по ресурсу, а не по URL: пять ссылок на YouTube и три на один
телеграм-канал — это два ресурса, а не восемь строк. Аккаунт выделяется в
отдельный ресурс только там, где путь и есть аккаунт (`t.me/канал`,
`*/@ник`); `youtube.com/watch?v=…` остаётся YouTube.

Считается только речь автора: пересланные сообщения пропускаются, как и в
`services/identifiers.py`. Моделей здесь нет — реестр доменов, морфология
для темы и точная сверка; поэтому стадия стоит миллисекунды.
"""

from __future__ import annotations

import re

from collections import Counter

from urllib.parse import urlsplit

from app.services import restricted_sources
from app.services.identifiers import _scan_message
from app.services.url_tools import (
    display_url,
    normalize_path,
    resource_scope,
    split_url_parts,
)

# Сколько ресурсов и примеров показывать. Потолок нужен не для экономии, а
# чтобы ответ не превращался в список всех ссылок чата: интересны повторные
# ресурсы, разовая ссылка остаётся в блоке контактов.
MAX_RESOURCES = 20
MAX_EXAMPLES = 3
MAX_QUOTES = 2
MAX_TOPICS = 5

KIND_LABELS = {
    "video": "видео",
    "music": "музыка",
    "news": "новости",
    "social": "соцсеть",
    "messenger": "мессенджер",
    "marketplace": "покупки",
    "docs": "документы",
    "code": "код",
    "education": "учёба",
    "government": "госсайт",
    "forum": "форум",
    "job": "работа",
    "crypto": "крипта",
    "torrent": "торренты",
    "adult": "18+",
    "gambling": "азартные игры",
    "dating": "знакомства",
    "travel": "поездки",
    "bank": "банк",
    "payment": "платежи",
    "health": "здоровье",
    "auto": "авто",
    "realty": "недвижимость",
    "sport": "спорт",
    "games": "игры",
    "food": "еда",
    "shortener": "сокращённая ссылка",
    "reference": "справка",
    "tools": "сервисы",
    "other": "другое",
}

_DOMAINS: dict[str, tuple[str, str]] = {}


def _register(kind: str, label: str, *hosts: str) -> None:
    for host in hosts:
        _DOMAINS[host] = (kind, label)


# --- Видео, музыка ---
_register("video", "YouTube", "youtube.com", "youtu.be")
_register("video", "VK Видео", "vkvideo.ru")
_register("video", "Rutube", "rutube.ru")
_register("video", "Vimeo", "vimeo.com")
_register("video", "Twitch", "twitch.tv")
_register("video", "TikTok", "tiktok.com")
_register("music", "Spotify", "spotify.com")
_register("music", "SoundCloud", "soundcloud.com")
_register("music", "Яндекс Музыка", "music.yandex.ru", "music.yandex.by")
_register("music", "Звук", "zvuk.com")

# --- Новости и СМИ ---
_register("news", "Onliner", "onliner.by")
_register("news", "БелТА", "belta.by")
_register("news", "СБ. Беларусь сегодня", "sb.by")
_register("news", "Звязда", "zviazda.by")
_register("news", "Новости Беларуси", "news.by")
_register("news", "СТВ", "ctv.by")
_register("news", "ОНТ", "ont.by")
_register("news", "Смартпресс", "smartpress.by")
_register("news", "Минск-Новости", "minsknews.by")
_register("news", "Наша Ніва", "nashaniva.com")
_register("news", "Радыё Свабода", "svaboda.org")
_register("news", "Еврорадио", "euroradio.fm")
_register("news", "Белсат", "belsat.eu")
_register("news", "Зеркало", "zerkalo.io")
_register("news", "Meduza", "meduza.io")
_register("news", "Лента.ру", "lenta.ru")
_register("news", "РБК", "rbc.ru")
_register("news", "Коммерсантъ", "kommersant.ru")
_register("news", "Российская газета", "rg.ru")
_register("news", "Sputnik Беларусь", "sputnik.by")
_register("news", "Телеграф", "telegraf.by")
_register("news", "Reform.news", "reform.news")
_register("news", "N1", "n1.by")
_register("news", "Интерфакс-Запад", "interfax.by")

# --- Соцсети и мессенджеры ---
_register("social", "VK", "vk.com", "vk.ru")
_register("social", "Одноклассники", "ok.ru")
_register("social", "Instagram", "instagram.com")
_register("social", "Facebook", "facebook.com", "fb.com")
_register("social", "X (Twitter)", "x.com", "twitter.com")
_register("social", "Threads", "threads.com", "threads.net")
_register("social", "Reddit", "reddit.com")
_register("social", "LinkedIn", "linkedin.com")
_register("social", "Pinterest", "pinterest.com")
_register("social", "Snapchat", "snapchat.com")
_register("social", "Tumblr", "tumblr.com")
_register("messenger", "Telegram", "t.me", "telegram.me", "telegram.dog")
_register("messenger", "WhatsApp", "wa.me", "whatsapp.com")
_register("messenger", "Discord", "discord.gg", "discord.com")
_register("messenger", "Viber", "viber.com")
_register("messenger", "Signal", "signal.me")
_register("messenger", "Max", "max.ru")
_register("messenger", "Zoom", "zoom.us")

# --- Покупки, документы, код ---
_register("marketplace", "Ozon", "ozon.ru")
_register("marketplace", "Wildberries", "wildberries.by", "wildberries.ru")
_register("marketplace", "AliExpress", "aliexpress.com", "aliexpress.ru")
_register("marketplace", "Kufar", "kufar.by")
_register("marketplace", "Deal.by", "deal.by")
_register("marketplace", "21vek.by", "21vek.by")
_register("marketplace", "Яндекс Маркет", "market.yandex.ru")
_register("marketplace", "eBay", "ebay.com")
_register("marketplace", "Amazon", "amazon.com")
_register("marketplace", "Etsy", "etsy.com")
_register("marketplace", "Мегамаркет", "megamarket.ru")
_register("docs", "Google Документы", "docs.google.com")
_register("docs", "Google Диск", "drive.google.com")
_register("docs", "Яндекс Диск", "disk.yandex.ru", "disk.yandex.by")
_register("docs", "Dropbox", "dropbox.com")
_register("docs", "Mega", "mega.nz")
_register("docs", "OneDrive", "1drv.ms", "onedrive.live.com")
_register("code", "GitHub", "github.com")
_register("code", "GitLab", "gitlab.com")
_register("code", "Bitbucket", "bitbucket.org")
_register("code", "Stack Overflow", "stackoverflow.com")
_register("code", "PyPI", "pypi.org")
_register("code", "npm", "npmjs.com")
_register("code", "Хабр", "habr.com")

# --- Учёба, госсайты, форумы, работа ---
_register("education", "Stepik", "stepik.org")
_register("education", "Coursera", "coursera.org")
_register("education", "Udemy", "udemy.com")
_register("education", "Duolingo", "duolingo.com")
_register("education", "Khan Academy", "khanacademy.org")
_register("education", "БГУ", "bsu.by")
_register("education", "БНТУ", "bntu.by")
_register("education", "БГЭУ", "bseu.by")
_register("education", "БГУИР", "bsuir.by")
_register("education", "ГрГУ", "grsu.by")
_register("government", "Национальный правовой портал", "pravo.by")
_register("government", "Президент РБ", "president.gov.by")
_register("government", "Совет Министров РБ", "government.by")
_register("government", "Мининформ РБ", "mininform.gov.by")
_register("government", "Министерство юстиции РБ", "minjust.gov.by")
_register("government", "Налоговая РБ", "nalog.gov.by")
_register("government", "ГТК РБ", "gtk.gov.by")
_register("government", "Портал РБ", "belarus.by", "portal.gov.by")
_register("forum", "4PDA", "4pda.to")
_register("forum", "Пикабу", "pikabu.ru")
_register("job", "Rabota.by", "rabota.by")
_register("job", "hh.ru", "hh.ru", "hh.by")
_register("job", "Praca.by", "praca.by")
_register("job", "Belmeta", "belmeta.com")

# --- Крипта, торренты, 18+, азартные игры, знакомства ---
_register("crypto", "Binance", "binance.com")
_register("crypto", "Bybit", "bybit.com")
_register("crypto", "CoinMarketCap", "coinmarketcap.com")
_register("crypto", "Coinbase", "coinbase.com")
_register("crypto", "Blockchain.com", "blockchain.com")
_register("torrent", "RuTracker", "rutracker.org")
_register("torrent", "Rutor", "rutor.info")
_register("torrent", "NNM-Club", "nnmclub.to")
_register("torrent", "Kinozal", "kinozal.tv")
_register("torrent", "Flibusta", "flibusta.is")
_register("adult", "Pornhub", "pornhub.com")
_register("adult", "XVideos", "xvideos.com")
_register("adult", "XNXX", "xnxx.com")
_register("adult", "OnlyFans", "onlyfans.com")
_register("adult", "xHamster", "xhamster.com")
_register("gambling", "1xBet", "1xbet.com")
_register("gambling", "Betwinner", "betwinner.com")
_register("gambling", "Melbet", "melbet.com")
_register("gambling", "Mostbet", "mostbet.com")
_register("gambling", "1win", "1win.com")
_register("gambling", "PokerStars", "pokerstars.com")
_register("gambling", "Winline", "winline.ru")
_register("dating", "Tinder", "tinder.com")
_register("dating", "Badoo", "badoo.com")
_register("dating", "Мамба", "mamba.ru")
_register("dating", "Bumble", "bumble.com")

# --- Поездки, банки, здоровье, авто, недвижимость, спорт, игры ---
_register("travel", "Booking.com", "booking.com")
_register("travel", "Airbnb", "airbnb.com")
_register("travel", "Aviasales", "aviasales.by", "aviasales.ru")
_register("travel", "Skyscanner", "skyscanner.net")
_register("travel", "Ryanair", "ryanair.com")
_register("travel", "Wizz Air", "wizzair.com")
_register("bank", "Беларусбанк", "belarusbank.by")
_register("bank", "Белагропромбанк", "belapb.by")
_register("bank", "Приорбанк", "priorbank.by")
_register("bank", "БПС-Сбербанк", "bspb.by")
_register("bank", "МТБанк", "mtbank.by")
_register("bank", "Альфа-Банк", "alfabank.by")
_register("payment", "PayPal", "paypal.com")
_register("payment", "Stripe", "stripe.com")
_register("payment", "WebPay", "webpay.by")
_register("payment", "bePaid", "bepaid.by")
_register("health", "103.by", "103.by")
_register("health", "Медпортал", "medportal.by")
_register("health", "Минздрав РБ", "minzdrav.gov.by")
_register("auto", "ABW", "abw.by")
_register("auto", "AV.by", "av.by")
_register("auto", "Kolesa", "kolesa.ru")
_register("auto", "Auto.ru", "auto.ru")
_register("auto", "Drom", "drom.ru")
_register("realty", "Realt.by", "realt.by")
_register("realty", "Domovita", "domovita.by")
_register("realty", "Госрегистр", "nca.by")
_register("sport", "Championat", "championat.com")
_register("sport", "Sports.ru", "sports.ru")
_register("sport", "Tribuna", "tribuna.com", "by.tribuna.com")
_register("games", "Steam", "store.steampowered.com", "steamcommunity.com")
_register("games", "Epic Games", "epicgames.com")
_register("games", "GOG", "gog.com")
_register("games", "Minecraft", "minecraft.net")
_register("food", "Едоставка", "edostavka.by")
_register("food", "Доставка.by", "dostavka.by")

# --- Сервисы и служебные ---
_register("shortener", "Сокращённая ссылка", "bit.ly", "tinyurl.com", "goo.gl", "clck.ru", "is.gd", "cutt.ly")
_register("reference", "Википедия", "wikipedia.org")
_register("tools", "ChatGPT", "chatgpt.com", "openai.com")
_register("tools", "Claude", "claude.ai")
_register("tools", "Google Переводчик", "translate.google.com")
_register("tools", "Google", "google.com")
_register("tools", "Яндекс", "yandex.ru", "yandex.by")

# Домены верхнего уровня, которые сами задают тип: любой `*.gov.by` —
# государственный сайт. Название для незнакомого хоста остаётся хостом.
_SUFFIX_RULES = ((".gov.by", "government"),)

# Слова пути, которые не называют тему: технические сегменты URL.
_SLUG_SKIP = frozenset(
    {
        "watch", "video", "videos", "post", "posts", "news", "novosti",
        "article", "articles", "reel", "reels", "stories", "story", "tv",
        "index", "view", "page", "pages", "product", "products", "item",
        "items", "catalog", "category", "search", "profile", "user", "users",
        "channel", "channels", "file", "files", "download", "share",
        "sharing", "docs", "document", "documents", "wiki", "photo", "photos",
        "kak", "chto", "eto", "kto", "kogda", "gde", "pochemu", "top",
        "best", "new", "all", "main", "home", "public", "status", "thread",
        "comments", "comment", "gallery", "playlist", "album", "audio",
        "track", "tracks", "open", "redirect", "link", "url", "html", "php",
    }
)

# Слова, которые называют не тему, а сам факт ссылки или общее понятие.
_GENERIC_TOPICS = frozenset(
    {
        "ссылка", "сайт", "канал", "видео", "ролик", "статья", "новость",
        "фото", "картинка", "пост", "запись", "страница", "группа", "профиль",
        "телеграм", "телеграмм", "ютуб", "интернет", "сеть", "приложение",
        "программа", "сервис", "файл", "документ", "человек", "люди", "время",
        "год", "день", "раз", "дело", "слово", "место", "штука", "тема",
        "вопрос", "ответ", "смотреть", "посмотреть", "читать", "прочитать",
        "найти", "скачать", "кинуть", "скинуть", "прислать", "отправить",
        "https", "http", "www", "com", "youtube", "telegram", "t", "me",
    }
)

# Транслитерация латинского слага в кириллицу: `/rybalka` → «рыбалка».
# Обратное направление не нужно — тема всё равно проверяется морфологией.
_TRANSLIT = (
    ("shch", "щ"), ("sch", "щ"), ("zh", "ж"), ("kh", "х"), ("ts", "ц"),
    ("ch", "ч"), ("sh", "ш"), ("yu", "ю"), ("ya", "я"), ("yo", "ё"),
    ("ju", "ю"), ("ja", "я"), ("je", "е"), ("ye", "е"),
    ("ay", "ай"), ("ey", "ей"), ("oy", "ой"), ("uy", "уй"), ("iy", "ий"),
    ("a", "а"), ("b", "б"), ("v", "в"), ("g", "г"), ("d", "д"), ("e", "е"),
    ("z", "з"), ("i", "и"), ("y", "ы"), ("k", "к"), ("l", "л"), ("m", "м"),
    ("n", "н"), ("o", "о"), ("p", "п"), ("r", "р"), ("s", "с"), ("t", "т"),
    ("u", "у"), ("f", "ф"), ("h", "х"), ("c", "ц"), ("q", "к"), ("w", "в"),
    ("x", "кс"), ("j", "дж"),
)


def _translit(text: str) -> str:
    result: list[str] = []
    index = 0
    while index < len(text):
        for source, target in _TRANSLIT:
            if text.startswith(source, index):
                result.append(target)
                index += len(source)
                break
        else:
            result.append(text[index])
            index += 1
    return "".join(result)


def _host_aliases(host: str):
    candidate = host
    while candidate:
        yield candidate
        index = candidate.find(".")
        if index < 0:
            return
        candidate = candidate[index + 1 :]


def _resource_type(host: str) -> tuple[str, str, bool]:
    """(тип, название, известен ли тип по реестру)."""
    for candidate in _host_aliases(host):
        found = _DOMAINS.get(candidate)
        if found is not None:
            return found[0], found[1], True
    for suffix, kind in _SUFFIX_RULES:
        if host.endswith(suffix):
            return kind, "", True
    return "other", "", False


def _slug_topic(url: str, skip_first: bool = False) -> str:
    """Тема из адреса: одно существительное или пустая строка."""
    try:
        path = normalize_path(urlsplit(url).path)
    except ValueError:
        return ""
    try:
        from app.services.interests_free import _is_labelable_term, _meaningful_lemmas
    except Exception:
        return ""

    segments = [segment for segment in path.lower().split("/") if segment]
    if skip_first and segments:
        # Первый сегмент пути — аккаунт (`ivan_petrov`), а не тема: убираем
        # его целиком, иначе ник «ivan_petrov» даёт тему «петров».
        segments = segments[1:]
    tokens = [
        token
        for segment in segments
        for token in re.split(r"[-_/.+]+", segment)
        if token
    ]
    for token in tokens:
        token = re.sub(r"[^a-z0-9]", "", token)
        if len(token) < 4 or token.isdigit() or token in _SLUG_SKIP:
            continue
        word = _translit(token) if re.fullmatch(r"[a-z0-9]+", token) else token
        for lemma in _meaningful_lemmas(word):
            if lemma in _GENERIC_TOPICS or lemma in _SLUG_SKIP:
                continue
            if _is_labelable_term(lemma):
                return lemma
    return ""


def _context_topic(texts: list[str]) -> str:
    """Тема из сообщений: слово, встретившееся минимум в двух репликах.

    Одно сообщение темой не считается — иначе «смотри, что нашёл» давало бы
    тему «находить». Два упоминания — уже повтор, а не случайное слово.
    """
    try:
        from app.services.interests_free import _is_labelable_term, _meaningful_lemmas
    except Exception:
        return ""

    counter: Counter = Counter()
    for text in texts:
        try:
            lemmas = set(_meaningful_lemmas(str(text or "")))
        except Exception:
            continue
        for lemma in lemmas:
            if lemma in _GENERIC_TOPICS:
                continue
            if _is_labelable_term(lemma):
                counter[lemma] += 1
    for lemma, count in counter.most_common():
        if count >= 2:
            return lemma
    return ""


def _confidence(known_type: bool, topic_source: str, count: int) -> float:
    """Уверенность типа и темы (не вероятность и не «опасность» ссылки)."""
    base = 0.85 if known_type else 0.35
    if topic_source == "url":
        base += 0.05
    elif topic_source == "text":
        base += 0.02
    if count >= 2:
        base += 0.03
    return round(min(0.95, base), 2)


def _clean_quote(text: str) -> str:
    quote = re.sub(r"\s+", " ", str(text or "")).strip()
    return quote[:200]


def _empty_block(note: str, scanned: int, skipped: int) -> dict:
    list_status = restricted_sources.status()
    return {
        "total": 0,
        "resourcesTotal": 0,
        "resources": [],
        "kinds": [],
        "topics": [],
        "restrictedCount": 0,
        "restrictedResources": [],
        "checked": bool(list_status.get("available")),
        "listSource": str(list_status.get("source") or ""),
        "listRetrievedAt": str(list_status.get("retrievedAt") or ""),
        "listEntries": int(list_status.get("entries") or 0),
        "scannedMessages": scanned,
        "skippedForwarded": skipped,
        "note": note,
    }


def _list_note(restricted_count: int) -> str:
    """Положительная заметка только о реально найденных совпадениях."""
    if restricted_count <= 0:
        return ""
    list_status = restricted_sources.status()
    if not list_status.get("available"):
        return ""
    date_text = str(list_status.get("retrievedAt") or "").strip()
    when = f" от {date_text}" if date_text else ""
    return (
        f"Обнаружено совпадений со списком: {restricted_count}. "
        f"Сверено с локальной копией Республиканского списка экстремистских "
        f"материалов{when}. Совпадение означает ссылку "
        "на внесённый в него материал, а не участие автора."
    )


def analyze_links(
    messages: list[str],
    dates: list | None = None,
    forwarded: list[bool] | None = None,
) -> dict:
    """Ссылки автора, сгруппированные по ресурсам, с типом и темой."""
    records: dict[str, dict] = {}
    scanned = 0
    skipped = 0

    for index, text in enumerate(messages or []):
        if forwarded and index < len(forwarded) and forwarded[index]:
            skipped += 1
            continue
        scanned += 1
        raw = str(text or "")
        date = str(dates[index] or "") if dates and index < len(dates) else ""
        seen_in_message: set[str] = set()

        try:
            found = _scan_message(raw)
        except Exception:
            continue
        for kind, value, _norm in found:
            if kind not in {"link", "social", "messenger"}:
                continue
            host, path, query, _scheme = split_url_parts(value)
            if not host:
                continue
            url = display_url(host, path, query)
            if url in seen_in_message:
                continue
            seen_in_message.add(url)

            record = records.get(url)
            if record is None:
                record = records[url] = {
                    "host": host,
                    "path": path,
                    "url": url,
                    "count": 0,
                    "dates": [],
                    "quotes": [],
                }
            record["count"] += 1
            if date:
                record["dates"].append(date)
            if len(record["quotes"]) < MAX_QUOTES:
                quote = _clean_quote(raw)
                if quote and quote not in record["quotes"]:
                    record["quotes"].append(quote)

    if not records:
        return _empty_block("", scanned, skipped)

    list_status = restricted_sources.status()
    groups: dict[str, dict] = {}
    for record in records.values():
        kind_hint, _hint_name, _hint_known = _resource_type(record["host"])
        group_key, scope = resource_scope(
            record["host"],
            record["path"],
            account_host=kind_hint in {"social", "messenger"},
        )
        group = groups.get(group_key)
        if group is None:
            group = groups[group_key] = {
                "host": record["host"],
                "path": scope,
                "count": 0,
                "dates": [],
                "quotes": [],
                "urls": [],
                "records": [],
                "topics": Counter(),
            }
        group["count"] += record["count"]
        group["dates"].extend(record["dates"])
        group["records"].append(record)
        for quote in record["quotes"]:
            if len(group["quotes"]) < MAX_QUOTES and quote not in group["quotes"]:
                group["quotes"].append(quote)
        if len(group["urls"]) < MAX_EXAMPLES:
            group["urls"].append(record["url"])
        topic = _slug_topic(record["url"], skip_first=bool(scope))
        if topic:
            group["topics"][topic] += record["count"]

    resources: list[dict] = []
    for group in groups.values():
        kind, name, known_type = _resource_type(group["host"])
        topic = ""
        topic_source = ""
        if group["topics"]:
            topic = group["topics"].most_common(1)[0][0]
            topic_source = "url"
        else:
            from_text = _context_topic(group["quotes"])
            if from_text:
                topic = from_text
                topic_source = "text"

        hit = None
        for record in group["records"]:
            hit = restricted_sources.match_url(record["url"])
            if hit:
                break

        signals = [
            f"ресурс: {name}" if kind != "other" else f"домен: {group['host']}"
        ]
        if topic_source == "url":
            signals.append(f"тема из адреса: {topic}")
        elif topic_source == "text":
            signals.append(f"тема из текста сообщений: {topic}")
        else:
            signals.append("тема не определена")
        if hit:
            signals.append("совпадение с Республиканским списком")

        dates = sorted(group["dates"])
        resources.append(
            {
                "host": group["host"],
                "path": group["path"],
                "name": name or group["host"],
                "kind": kind,
                "kindLabel": KIND_LABELS.get(kind, "другое"),
                "topic": topic,
                "count": group["count"],
                "firstSeen": dates[0] if dates else "",
                "lastSeen": dates[-1] if dates else "",
                "examples": group["urls"][:MAX_EXAMPLES],
                "quotes": group["quotes"][:MAX_QUOTES],
                "confidence": _confidence(known_type, topic_source, group["count"]),
                "signals": signals,
                "restricted": bool(hit),
                "restrictedLabel": hit["label"] if hit else "",
                "restrictedListedAt": hit["listedAt"] if hit else "",
                "restrictedRecord": hit["record"] if hit else "",
            }
        )

    resources.sort(key=lambda item: (-item["count"], item["name"]))
    kind_counts: Counter = Counter()
    topic_counts: Counter = Counter()
    for resource in resources:
        kind_counts[resource["kind"]] += resource["count"]
        if resource["topic"]:
            topic_counts[resource["topic"]] += resource["count"]

    limited = [item for item in resources if item["restricted"]]
    for item in resources:
        if item["restricted"]:
            continue
        if len(limited) >= MAX_RESOURCES:
            break
        limited.append(item)
    restricted_count = sum(
        item["count"] for item in resources if item["restricted"]
    )
    restricted_resources = [
        f"{item['name']} {item['path']}".strip()
        for item in limited
        if item["restricted"]
    ]

    return {
        "total": sum(item["count"] for item in resources),
        "resourcesTotal": len(resources),
        "resources": limited,
        "kinds": [
            {"kind": kind, "label": KIND_LABELS.get(kind, "другое"), "count": count}
            for kind, count in kind_counts.most_common()
        ],
        "topics": [
            {"name": name, "count": count}
            for name, count in topic_counts.most_common(MAX_TOPICS)
        ],
        "restrictedCount": restricted_count,
        "restrictedResources": restricted_resources[:5],
        "checked": bool(list_status.get("available")),
        "listSource": str(list_status.get("source") or ""),
        "listRetrievedAt": str(list_status.get("retrievedAt") or ""),
        "listEntries": int(list_status.get("entries") or 0),
        "scannedMessages": scanned,
        "skippedForwarded": skipped,
        "note": _list_note(restricted_count),
    }


__all__ = ["KIND_LABELS", "analyze_links"]
