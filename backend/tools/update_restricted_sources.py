"""Собрать локальную копию Республиканского списка экстремистских материалов.

Список публикует Министерство информации РБ:
`https://mininform.gov.by/ru/extrim-material-ru` — таблица с пагинацией,
в каждой записи есть вид материала, наименование с идентификаторами
(адреса сайтов, телеграм-каналы, аккаунты соцсетей), решение суда и дата.

Зачем отдельная утилита, а не запрос на каждый профиль:

- список меняется, а профиль должен быть воспроизводимым: в ответе видно,
  на какую дату копия и сколько в ней записей;
- в записях есть имена и аккаунты частных лиц — такие данные не кладутся в
  git и в архив, поэтому копия собирается локально;
- сеть во время анализа не нужна: профиль не ходит на минinform, а сверяется
  с уже собранным файлом.

Примеры:

    # последние 50 страниц (≈500 записей), в путь из окружения
    docker compose exec backend python tools/update_restricted_sources.py

    # весь список (несколько тысяч записей, ~5-10 минут)
    docker compose exec backend python tools/update_restricted_sources.py --all

    # проверить разбор, ничего не записывая
    python tools/update_restricted_sources.py --pages 3 --dry-run

Формат результата описан в `app/services/restricted_sources.py`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

from datetime import date
from html import unescape
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.restricted_sources import (  # noqa: E402
    LIST_SOURCE,
    LIST_SOURCE_URL,
)
from app.services.url_tools import match_path, split_url  # noqa: E402

USER_AGENT = "a-t-profiler/1.0 (research prototype; contact: local)"
DEFAULT_PAGES = 50
DEFAULT_DELAY = 0.4

_ROW_RE = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S | re.I)
_CELL_RE = re.compile(r"<td[^>]*>(.*?)</td>", re.S | re.I)
_TAG_RE = re.compile(r"<[^>]+>")
_PAGE_LINK_RE = re.compile(r"/extrim-material-ru/page/(\d+)", re.I)

_URL_RE = re.compile(r"https?://[^\s<>\"«»]+", re.I)
_TG_RE = re.compile(r"(?<![\w./@])t\.me/[A-Za-z0-9_]{3,}", re.I)
_BARE_RE = re.compile(
    r"(?<![\w./@-])(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+"
    r"(?:by|ru|com|org|net|io|me|tv|info|pro|site|online|store|ua|kz|pl|lt|"
    r"lv|de|uk|eu)(?:/[^\s,;\"«»]*)?",
    re.I,
)

_TRAILING = ".,;:!?)»\"'"


def cell_text(html: str) -> str:
    value = _TAG_RE.sub(" ", str(html or ""))
    value = unescape(value).replace("\xa0", " ")
    return re.sub(r"\s+", " ", value).strip()


def parse_rows(html: str) -> list[dict]:
    """Строки таблицы: вид, наименование с идентификаторами, решение, дата."""
    rows: list[dict] = []
    for row_html in _ROW_RE.findall(html or ""):
        cells = [cell_text(cell) for cell in _CELL_RE.findall(row_html)]
        if len(cells) < 4:
            continue
        kind, name, decision, listed = cells[0], cells[1], cells[2], cells[3]
        if not name or not listed:
            continue
        rows.append(
            {
                "kind": kind,
                "name": name,
                "decision": decision,
                "listed": _iso_date(listed),
            }
        )
    return rows


def _iso_date(value: str) -> str:
    match = re.search(r"(\d{1,2})\.(\d{1,2})\.(\d{4})", str(value or ""))
    if not match:
        return str(value or "").strip()[:20]
    day, month, year = match.groups()
    return f"{year}-{int(month):02d}-{int(day):02d}"


def extract_identifiers(text: str) -> list[str]:
    """Адреса сайтов, каналы и аккаунты из описания записи."""
    found: list[str] = []
    seen: set[str] = set()
    for pattern in (_URL_RE, _TG_RE, _BARE_RE):
        for match in pattern.finditer(str(text or "")):
            value = match.group(0).strip().rstrip(_TRAILING)
            key = value.lower()
            if key and key not in seen:
                seen.add(key)
                found.append(value)
    return found


def _label(text: str) -> str:
    value = _URL_RE.sub(" ", str(text or ""))
    value = _TG_RE.sub(" ", value)
    value = _BARE_RE.sub(" ", value)
    value = re.sub(r"\s+", " ", value).strip(" .,;:-")
    return value[:200]


def build_items(rows: list[dict], skip_hosts: set[str]) -> tuple[list[dict], dict]:
    """Записи списка -> элементы сверки (домен или аккаунт)."""
    items: list[dict] = []
    seen: set[tuple[str, str]] = set()
    stats = {"rows": len(rows), "withIdentifiers": 0, "skipped": 0, "domains": 0, "paths": 0}

    for row in rows:
        identifiers = extract_identifiers(row.get("name", ""))
        if not identifiers:
            stats["skipped"] += 1
            continue
        stats["withIdentifiers"] += 1
        for identifier in identifiers:
            host, path, _scheme = split_url(identifier)
            if not host or host in skip_hosts:
                continue
            if any(host == skipped or host.endswith("." + skipped) for skipped in skip_hosts):
                continue
            path_key = match_path(host, path)
            key = (host, path_key)
            if key in seen:
                continue
            seen.add(key)
            item = {
                "match": "path" if path_key else "domain",
                "host": host,
                "pathKey": path_key,
                "label": _label(row.get("name", "")),
                "listedAt": row.get("listed", ""),
                "record": str(row.get("decision") or "")[:300],
            }
            if path_key:
                stats["paths"] += 1
            else:
                stats["domains"] += 1
            items.append(item)
    stats["items"] = len(items)
    return items, stats


def fetch_page(page: int, base: str, timeout: float = 30.0) -> str:
    url = base if page <= 1 else f"{base}/page/{page}"
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=timeout) as response:
        return response.read().decode("utf-8", errors="replace")


def last_page(html: str) -> int:
    pages = [int(value) for value in _PAGE_LINK_RE.findall(html or "")]
    return max(pages) if pages else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages", type=int, default=DEFAULT_PAGES,
                        help=f"сколько последних страниц скачать (по умолчанию {DEFAULT_PAGES})")
    parser.add_argument("--all", action="store_true", help="скачать весь список")
    parser.add_argument("--out", default="", help="куда сохранить JSON")
    parser.add_argument("--delay", type=float, default=DEFAULT_DELAY,
                        help="пауза между запросами, секунды")
    parser.add_argument("--dry-run", action="store_true", help="только показать разбор")
    parser.add_argument("--source-url", default=LIST_SOURCE_URL, help="адрес списка")
    args = parser.parse_args()

    out_path = Path(
        args.out
        or os.getenv("RESTRICTED_SOURCES_PATH", "").strip()
        or Path(__file__).resolve().parents[1] / "app" / "data" / "restricted_sources.json"
    )

    print(f"Источник: {args.source_url}")
    try:
        first = fetch_page(1, args.source_url)
    except (HTTPError, URLError, TimeoutError) as exc:
        print(f"Не удалось открыть список: {exc}")
        return 2

    total_pages = last_page(first)
    pages = total_pages if args.all else max(1, min(args.pages, total_pages))
    print(f"Страниц в списке: {total_pages}; скачиваю: {pages}")

    rows: list[dict] = parse_rows(first)
    fetched = 1
    for page in range(2, pages + 1):
        time.sleep(max(0.0, args.delay))
        try:
            html = fetch_page(page, args.source_url)
        except (HTTPError, URLError, TimeoutError) as exc:
            print(f"  страница {page}: пропущена ({exc})")
            continue
        rows.extend(parse_rows(html))
        fetched += 1
        if page % 10 == 0:
            print(f"  страниц: {fetched}, записей: {len(rows)}")

    items, stats = build_items(rows, {"mininform.gov.by"})
    print(
        f"Записей: {stats['rows']}, с идентификаторами: {stats['withIdentifiers']}, "
        f"элементов сверки: {stats['items']} "
        f"(доменов {stats['domains']}, аккаунтов {stats['paths']}), "
        f"без ссылок: {stats['skipped']}"
    )

    if not items:
        print("Ни одной ссылки не найдено — файл не записан.")
        return 3

    if args.dry_run:
        for item in items[:10]:
            print(
                f"  [{item['match']}] {item['host']}/{item['pathKey']} "
                f"· {item['listedAt']} · {item['label'][:80]}"
            )
        print("Dry-run: файл не записан.")
        return 0

    payload = {
        "schema": 1,
        "source": LIST_SOURCE,
        "sourceUrl": args.source_url,
        "retrievedAt": date.today().isoformat(),
        "pages": fetched,
        "records": stats["rows"],
        "items": items,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    tmp_path.replace(out_path)
    print(f"Записано: {out_path} ({len(items)} записей)")
    print("Копия не коммитится: в списке есть имена и аккаунты частных лиц.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
