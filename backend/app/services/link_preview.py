"""Явный предпросмотр ссылки: HTML-метаданные и OG/Twitter-изображение.

Этот модуль НЕ входит в автоматический анализ профиля и риск-каскад. Он
вызывается только отдельным действием пользователя через
`POST /telegram/link-preview`. Скрипты страницы не исполняются, сырой HTML
наружу не возвращается. Изображение проходит тот же SSRF-контур, уменьшается
Pillow и возвращается как data URL, поэтому браузер не обращается к трекеру.

SSRF-защита: разрешены только http/https и порты 80/443, без credentials.
Хост проверяется до запроса, проверяются ВСЕ адреса DNS, а соединение
фиксируется на проверенном адресе (защита от DNS rebinding). Каждый redirect
проверяется заново вручную; автоматическое следование httpx выключено.
"""

from __future__ import annotations

import base64
import codecs
from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import dataclass
from html.parser import HTMLParser
import io
import ipaddress
import json
import logging
import queue
import re
import socket
import threading
import time
from typing import Iterable
from urllib.parse import urlencode, urljoin, urlsplit, urlunsplit
import zlib

import httpcore
import httpx

logger = logging.getLogger(__name__)

_MAX_URL_LENGTH = 8192
_HTML_TYPES = frozenset({"text/html", "application/xhtml+xml"})
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_META_KEYS = frozenset(
    {
        "og:title",
        "og:description",
        "og:site_name",
        "og:image",
        "og:image:secure_url",
        "og:image:alt",
        "twitter:title",
        "twitter:description",
        "twitter:site",
        "twitter:site:name",
        "twitter:image",
        "twitter:image:src",
        "twitter:image:alt",
        "description",
    }
)
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_CHARSET_RE = re.compile(r"charset\s*=\s*[\"']?\s*([a-zA-Z0-9._:-]+)", re.IGNORECASE)
_META_CHARSET_RE = re.compile(
    r"<meta\b[^>]*charset\s*=\s*[\"']?\s*([a-zA-Z0-9._:-]+)", re.IGNORECASE
)
_NAT64_NETWORK = ipaddress.ip_network("64:ff9b::/96")


class _PreviewFailure(Exception):
    """Безопасная причина отказа: текст note не содержит деталей исключения."""

    def __init__(self, status: str, note: str):
        super().__init__(note)
        self.status = status
        self.note = note


@dataclass(frozen=True)
class _Target:
    url: str
    scheme: str
    host: str
    port: int


class _PinnedNetworkBackend(httpcore.SyncBackend):
    """Соединяться только с адресами, уже проверенными `_validate_target`."""

    def __init__(self, host: str, addresses: Iterable[str]):
        super().__init__()
        self._host = host.lower().rstrip(".")
        self._addresses = tuple(dict.fromkeys(addresses))

    def connect_tcp(
        self,
        host,
        port,
        timeout=None,
        local_address=None,
        socket_options=None,
    ):
        actual = str(host).lower().rstrip(".")
        if actual != self._host or not self._addresses:
            raise httpcore.NetworkError("Unexpected link-preview host")

        # Несколько адресов дают отказоустойчивость, но общий connect-timeout
        # остаётся одним: второй адрес не получает ещё полные N секунд.
        deadline = None if timeout is None else time.monotonic() + timeout
        options = tuple(socket_options or ())
        last_error: Exception | None = None
        for address in self._addresses:
            remaining = timeout
            if deadline is not None:
                remaining = max(0.001, deadline - time.monotonic())
            try:
                return super().connect_tcp(
                    address, port, remaining, local_address, options
                )
            except (OSError, httpcore.NetworkError) as exc:
                last_error = exc
        if last_error is not None:
            raise last_error
        raise httpcore.NetworkError("No validated link-preview address")


class _MetadataParser(HTMLParser):
    """Читает только title/meta в head; HTML никогда не возвращается наружу."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.meta: dict[str, str] = {}
        self._title_parts: list[str] = []
        self._in_title = False
        self._in_head = False
        self._head_seen = False
        self._body_seen = False
        self._ignored_depth = 0

    @property
    def title(self) -> str:
        return "".join(self._title_parts)

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag == "head":
            self._in_head = True
            self._head_seen = True
            return
        if tag == "body":
            self._body_seen = True
            self._in_head = False
            return
        if tag in {"script", "style", "template"}:
            self._ignored_depth += 1
            return
        if self._ignored_depth:
            return
        if not (self._in_head or (not self._head_seen and not self._body_seen)):
            return
        if tag == "title":
            self._in_title = True
            return
        if tag != "meta":
            return
        attributes = {str(key).lower(): str(value or "") for key, value in attrs}
        key = (attributes.get("property") or attributes.get("name") or "").lower()
        if key in _META_KEYS and key not in self.meta:
            self.meta[key] = attributes.get("content", "")

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag == "head":
            self._in_head = False
            return
        if tag in {"script", "style", "template"} and self._ignored_depth:
            self._ignored_depth -= 1
            return
        if tag == "title":
            self._in_title = False

    def handle_data(self, data):
        if self._in_title and not self._ignored_depth:
            self._title_parts.append(data)


class _OEmbedParser(HTMLParser):
    """Текст и media-изображения из безопасного HTML-фрагмента oEmbed."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.text_parts: list[str] = []
        self.images: list[str] = []
        self._ignored_depth = 0

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag in {"script", "style", "template"}:
            self._ignored_depth += 1
            return
        if self._ignored_depth:
            return
        if tag == "img":
            attributes = {str(key).lower(): str(value or "") for key, value in attrs}
            if attributes.get("src"):
                self.images.append(attributes["src"])

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)

    def handle_endtag(self, tag):
        if tag.lower() in {"script", "style", "template"} and self._ignored_depth:
            self._ignored_depth -= 1

    def handle_data(self, data):
        if not self._ignored_depth:
            self.text_parts.append(data)


# OrderedDict + lock: ограниченный TTL-кэш безопасен при параллельных запросах.
_CACHE: OrderedDict[tuple, tuple[float, dict]] = OrderedDict()
_CACHE_LOCK = threading.Lock()
# DNS может зависнуть в системном resolver дольше HTTP-timeout. Держим не
# больше четырёх таких ожиданий: таймаут не должен оставлять API «висеть».
_DNS_SLOTS = threading.BoundedSemaphore(4)


def clear_cache() -> None:
    """Очистить метаданные (нужно тестам и административной диагностике)."""
    with _CACHE_LOCK:
        _CACHE.clear()


def _result(
    status: str,
    *,
    url: str = "",
    title: str = "",
    description: str = "",
    site_name: str = "",
    image_data_url: str = "",
    note: str = "",
) -> dict:
    return {
        "status": status,
        "url": url,
        "title": title,
        "description": description,
        "siteName": site_name,
        "imageDataUrl": image_data_url,
        "note": note,
    }


def _clean_text(value: str, limit: int) -> str:
    text = _CONTROL_CHARS.sub("", str(value or ""))
    return " ".join(text.split())[:limit]


def _parse_url(raw_url: str) -> _Target:
    """Синтаксические проверки без DNS; credentials никогда не попадут в запрос."""
    raw = str(raw_url or "").strip()
    if not raw or len(raw) > _MAX_URL_LENGTH:
        raise _PreviewFailure("blocked", "Недопустимый URL")
    if any(ch.isspace() for ch in raw) or "\\" in raw or any(ord(ch) < 32 for ch in raw):
        raise _PreviewFailure("blocked", "Недопустимый URL")
    try:
        parts = urlsplit(raw)
        scheme = parts.scheme.lower()
        host = parts.hostname
        port = parts.port
    except (TypeError, ValueError):
        raise _PreviewFailure("blocked", "Недопустимый URL") from None

    if scheme not in {"http", "https"} or not host:
        raise _PreviewFailure("blocked", "Разрешены только HTTP и HTTPS")
    if parts.username is not None or parts.password is not None:
        raise _PreviewFailure("blocked", "URL с логином или паролем запрещён")
    if "%" in host:
        raise _PreviewFailure("blocked", "Недопустимый хост URL")

    host = host.lower().rstrip(".")
    if (
        not host
        or host == "localhost"
        or host.endswith(".localhost")
        or host.endswith(".local")
    ):
        raise _PreviewFailure("blocked", "Локальные адреса запрещены")
    try:
        host = host.encode("idna").decode("ascii")
    except (UnicodeError, ValueError):
        raise _PreviewFailure("blocked", "Недопустимый хост URL") from None
    # IDNA может превратить иной разделитель в точку (`foo。local`), поэтому
    # локальные суффиксы проверяются ещё раз после нормализации.
    if (
        host == "localhost"
        or host.endswith(".localhost")
        or host.endswith(".local")
    ):
        raise _PreviewFailure("blocked", "Локальные адреса запрещены")

    if port is None:
        port = 443 if scheme == "https" else 80
    if port not in {80, 443}:
        raise _PreviewFailure("blocked", "Разрешены только порты 80 и 443")

    # Fragment не отправляется на сервер и не влияет на содержимое страницы.
    netloc = f"[{host}]" if ":" in host else host
    if port != (443 if scheme == "https" else 80):
        netloc = f"{netloc}:{port}"
    canonical = urlunsplit((scheme, netloc, parts.path, parts.query, ""))
    return _Target(canonical, scheme, host, port)


def _ensure_public_ip(value: str) -> str:
    try:
        address = ipaddress.ip_address(value)
    except ValueError:
        raise _PreviewFailure("blocked", "Недопустимый IP-адрес") from None

    # Переходные IPv6-форматы также могут скрывать loopback/private IPv4.
    embedded: ipaddress.IPv4Address | None = None
    if isinstance(address, ipaddress.IPv6Address):
        if address.ipv4_mapped is not None:
            embedded = address.ipv4_mapped
        elif address.sixtofour is not None:
            embedded = address.sixtofour
        elif address.teredo is not None:
            for item in address.teredo:
                _ensure_public_ip(str(item))
        elif address in _NAT64_NETWORK:
            embedded = ipaddress.IPv4Address(int(address) & 0xFFFFFFFF)
    if embedded is not None:
        _ensure_public_ip(str(embedded))

    if (
        not address.is_global
        or address.is_private
        or address.is_loopback
        or address.is_link_local
        or address.is_multicast
        or address.is_reserved
        or address.is_unspecified
    ):
        raise _PreviewFailure("blocked", "Внутренние и непубличные адреса запрещены")
    return str(address)


def _resolve_public_addresses(target: _Target, timeout: float = 5.0) -> tuple[str, ...]:
    """Проверить каждый ответ DNS; смешанный public/private список отклоняется.

    Системный `getaddrinfo` не принимает timeout и в нерабочей сети может
    зависнуть на десятки секунд. Поэтому DNS ограничен тем же бюджетом времени,
    что и HTTP; одновременно живёт не больше четырёх daemon-потоков.
    """
    try:
        literal = ipaddress.ip_address(target.host)
    except ValueError:
        literal = None
    if literal is not None:
        return (_ensure_public_ip(str(literal)),)

    slot = _DNS_SLOTS
    if not slot.acquire(blocking=False):
        raise _PreviewFailure("error", "Не удалось проверить адрес страницы")
    answers: queue.Queue = queue.Queue(maxsize=1)

    def lookup() -> None:
        try:
            try:
                records = socket.getaddrinfo(
                    target.host,
                    target.port,
                    family=socket.AF_UNSPEC,
                    type=socket.SOCK_STREAM,
                    proto=socket.IPPROTO_TCP,
                )
            except (OSError, UnicodeError) as exc:
                answers.put((None, exc))
            else:
                answers.put((records, None))
        finally:
            slot.release()

    threading.Thread(target=lookup, name="a-t-link-dns", daemon=True).start()
    try:
        records, error = answers.get(timeout=max(0.001, timeout))
    except queue.Empty:
        raise _PreviewFailure("error", "Не удалось проверить адрес страницы") from None
    if error is not None:
        raise _PreviewFailure("error", "Не удалось проверить адрес страницы") from None

    addresses: list[str] = []
    for family, _socktype, _proto, _canonname, sockaddr in records:
        if family not in {socket.AF_INET, socket.AF_INET6} or not sockaddr:
            continue
        addresses.append(_ensure_public_ip(str(sockaddr[0])))
    if not addresses:
        raise _PreviewFailure("error", "Не удалось проверить адрес страницы")
    return tuple(dict.fromkeys(addresses))


def _validate_target(url: str, timeout: float = 5.0) -> tuple[_Target, tuple[str, ...]]:
    target = _parse_url(url)
    return target, _resolve_public_addresses(target, timeout)


def _pinned_transport(target: _Target, addresses: tuple[str, ...]) -> httpx.HTTPTransport:
    # httpx 0.28 не предоставляет network_backend в HTTPTransport.__init__.
    # Сохраняем его SSL context (системный trust store) и подменяем только TCP
    # backend: TLS по-прежнему проверяет исходное имя хоста, а не IP.
    transport = httpx.HTTPTransport(trust_env=False, retries=0)
    original_pool = transport._pool
    transport._pool = httpcore.ConnectionPool(
        ssl_context=original_pool._ssl_context,
        max_connections=1,
        max_keepalive_connections=0,
        retries=0,
        network_backend=_PinnedNetworkBackend(target.host, addresses),
    )
    original_pool.close()
    return transport


def _decode_html(body: bytes, content_type: str) -> str:
    if body.startswith(codecs.BOM_UTF8):
        return body.decode("utf-8-sig", errors="replace")
    if body.startswith(codecs.BOM_UTF16_LE):
        return body.decode("utf-16", errors="replace")
    if body.startswith(codecs.BOM_UTF16_BE):
        return body.decode("utf-16", errors="replace")

    match = _CHARSET_RE.search(content_type)
    if match is None:
        prefix = body[:4096].decode("ascii", errors="ignore")
        match = _META_CHARSET_RE.search(prefix)
    encoding = match.group(1) if match else "utf-8"
    try:
        codecs.lookup(encoding)
    except LookupError:
        encoding = "utf-8"
    try:
        return body.decode(encoding, errors="replace")
    except (LookupError, UnicodeError):
        return body.decode("utf-8", errors="replace")


def _inflate(body: bytes, max_bytes: int, *, gzip: bool, raw: bool = False) -> bytes:
    try:
        decoder = zlib.decompressobj(
            (16 + zlib.MAX_WBITS) if gzip else (-zlib.MAX_WBITS if raw else zlib.MAX_WBITS)
        )
        output = decoder.decompress(body, max_bytes + 1)
        if len(output) > max_bytes or decoder.unconsumed_tail:
            raise _PreviewFailure("error", "Страница превышает лимит размера")
        output += decoder.flush(max_bytes + 1 - len(output))
        if len(output) > max_bytes:
            raise _PreviewFailure("error", "Страница превышает лимит размера")
        if not decoder.eof:
            raise _PreviewFailure("error", "Не удалось прочитать страницу")
        return output
    except zlib.error:
        raise _PreviewFailure("error", "Не удалось прочитать страницу") from None


def _read_body(
    response: httpx.Response,
    max_bytes: int,
    deadline: float | None = None,
    *,
    html_head: bool = False,
) -> bytes:
    """Ограничиваем поток байтов; для HTML достаточно прочитать ``<head>``."""
    declared = response.headers.get("content-length")
    if declared is not None and not html_head:
        try:
            if int(declared) > max_bytes:
                raise _PreviewFailure("error", "Страница превышает лимит размера")
        except ValueError:
            pass

    chunks: list[bytes] = []
    total = 0
    for chunk in response.iter_raw():
        if deadline is not None and time.monotonic() >= deadline:
            raise _PreviewFailure("error", "Время предпросмотра истекло")
        if not chunk:
            continue
        total += len(chunk)
        if total > max_bytes:
            raise _PreviewFailure("error", "Страница превышает лимит размера")
        chunks.append(chunk)
        if html_head and b"</head" in b"".join(chunks).lower():
            break
    if deadline is not None and time.monotonic() >= deadline:
        raise _PreviewFailure("error", "Время предпросмотра истекло")
    body = b"".join(chunks)

    encoding = response.headers.get("content-encoding", "identity").strip().lower()
    if encoding in {"", "identity"}:
        return body
    if encoding in {"gzip", "x-gzip"}:
        return _inflate(body, max_bytes, gzip=True)
    if encoding == "deflate":
        try:
            return _inflate(body, max_bytes, gzip=False)
        except _PreviewFailure as exc:
            if exc.note != "Не удалось прочитать страницу":
                raise
        return _inflate(body, max_bytes, gzip=False, raw=True)
    raise _PreviewFailure("unsupported", "Сжатие страницы не поддерживается")


def _parse_metadata(body: bytes, content_type: str) -> dict[str, str]:
    parser = _MetadataParser()
    parser.feed(_decode_html(body, content_type))
    parser.close()
    meta = parser.meta
    return {
        "title": _clean_text(
            meta.get("og:title") or parser.title or meta.get("twitter:title"), 300
        ),
        "description": _clean_text(
            meta.get("og:description")
            or meta.get("twitter:description")
            or meta.get("description"),
            1000,
        ),
        "siteName": _clean_text(
            meta.get("og:site_name")
            or meta.get("twitter:site:name")
            or meta.get("twitter:site"),
            200,
        ),
        "image": _clean_text(
            meta.get("og:image:secure_url")
            or meta.get("og:image")
            or meta.get("twitter:image")
            or meta.get("twitter:image:src"),
            8192,
        ),
        "imageAlt": _clean_text(
            meta.get("og:image:alt") or meta.get("twitter:image:alt"), 300
        ),
    }


def _read_response(client: httpx.Client, target: _Target, max_bytes: int, deadline: float | None = None) -> tuple[dict | None, str | None]:
    with client.stream("GET", target.url) as response:
        if response.status_code in _REDIRECT_STATUSES:
            location = response.headers.get("location")
            if location:
                try:
                    next_url = urljoin(target.url, location)
                except ValueError:
                    raise _PreviewFailure("blocked", "Недопустимый redirect") from None
                return None, next_url

        if not 200 <= response.status_code < 300:
            raise _PreviewFailure("error", "Страница недоступна")

        content_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if content_type not in _HTML_TYPES:
            return _result(
                "unsupported",
                url=str(response.url),
                note="Страница не является HTML",
            ), None

        body = _read_body(response, max_bytes, deadline, html_head=True)
        metadata = _parse_metadata(body, response.headers.get("content-type", ""))
        result = _result(
            "ok",
            url=str(response.url),
            title=metadata["title"],
            description=metadata["description"],
            site_name=metadata["siteName"],
        )
        if metadata["image"]:
            try:
                result["_imageSource"] = urljoin(str(response.url), metadata["image"])
            except ValueError:
                pass
        if metadata["imageAlt"]:
            result["_imageAlt"] = metadata["imageAlt"]
        return result, None


def _follow_redirects(
    start_url: str,
    *,
    timeout: float,
    max_bytes: int,
    max_redirects: int,
    transport: httpx.BaseTransport | None,
    deadline: float | None = None,
) -> dict:
    headers = {
        "User-Agent": "A-T-LinkPreview/1.0 (metadata only)",
        "Accept": "text/html,application/xhtml+xml",
        # Считаем байты по сети. gzip/deflate тоже умеем читать с тем же
        # потолком уже после распаковки; identity исключает лишнюю работу.
        "Accept-Encoding": "identity",
    }
    custom_client = (
        httpx.Client(
            transport=transport,
            timeout=timeout,
            follow_redirects=False,
            trust_env=False,
            headers=headers,
        )
        if transport is not None
        else None
    )
    current_url = start_url
    deadline = deadline if deadline is not None else time.monotonic() + timeout
    try:
        for followed in range(max_redirects + 1):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise _PreviewFailure("error", "Время предпросмотра истекло")
            target, addresses = _validate_target(current_url, timeout=remaining)
            if custom_client is not None:
                context = nullcontext(custom_client)
            else:
                context = httpx.Client(
                    transport=_pinned_transport(target, addresses),
                    timeout=remaining,
                    follow_redirects=False,
                    trust_env=False,
                    headers=headers,
                )
            with context as client:
                result, next_url = _read_response(client, target, max_bytes, deadline)
            if result is not None:
                return result
            if followed >= max_redirects:
                raise _PreviewFailure("blocked", "Слишком много перенаправлений")
            current_url = str(next_url)
        raise _PreviewFailure("blocked", "Слишком много перенаправлений")
    finally:
        if custom_client is not None:
            custom_client.close()


def _oembed_endpoint(target: _Target) -> str:
    """Официальные endpoint'ы без ключа API для соцсетей с закрытым HTML."""
    path = target.url.split("/", 3)[3] if target.url.count("/") >= 3 else ""
    if target.host in {"x.com", "twitter.com", "mobile.twitter.com"} and re.search(r"(?:^|/)status/\d+", path):
        return "https://publish.twitter.com/oembed?" + urlencode(
            {"url": target.url, "omit_script": "true"}
        )
    if target.host in {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"}:
        return "https://www.youtube.com/oembed?" + urlencode(
            {"url": target.url, "format": "json"}
        )
    return ""


def _fetch_oembed(
    endpoint: str,
    *,
    timeout: float,
    max_bytes: int,
    max_redirects: int,
    deadline: float,
    transport: httpx.BaseTransport | None,
) -> dict:
    """JSON oEmbed через тот же pinned/SSRF-контур, что и HTML."""
    headers = {
        "User-Agent": "A-T-LinkPreview/1.0 (oembed metadata)",
        "Accept": "application/json",
        "Accept-Encoding": "identity",
    }
    custom_client = (
        httpx.Client(
            transport=transport,
            timeout=timeout,
            follow_redirects=False,
            trust_env=False,
            headers=headers,
        )
        if transport is not None
        else None
    )
    current_url = endpoint
    try:
        for followed in range(max_redirects + 1):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise _PreviewFailure("error", "Время предпросмотра истекло")
            target, addresses = _validate_target(current_url, timeout=remaining)
            context = (
                nullcontext(custom_client)
                if custom_client is not None
                else httpx.Client(
                    transport=_pinned_transport(target, addresses),
                    timeout=remaining,
                    follow_redirects=False,
                    trust_env=False,
                    headers=headers,
                )
            )
            with context as client:
                with client.stream("GET", target.url) as response:
                    if response.status_code in _REDIRECT_STATUSES:
                        location = response.headers.get("location")
                        if location:
                            if followed >= max_redirects:
                                raise _PreviewFailure("blocked", "Слишком много перенаправлений")
                            try:
                                current_url = urljoin(target.url, location)
                            except ValueError:
                                raise _PreviewFailure("blocked", "Недопустимый redirect") from None
                            continue
                    if not 200 <= response.status_code < 300:
                        raise _PreviewFailure("error", "oEmbed недоступен")
                    content_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
                    if content_type not in {"application/json", "text/javascript"}:
                        raise _PreviewFailure("unsupported", "oEmbed не вернул JSON")
                    body = _read_body(response, max_bytes, deadline)
            try:
                value = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                raise _PreviewFailure("error", "oEmbed вернул некорректный JSON") from None
            if not isinstance(value, dict):
                raise _PreviewFailure("error", "oEmbed вернул некорректный JSON")
            return value
        raise _PreviewFailure("blocked", "Слишком много перенаправлений")
    finally:
        if custom_client is not None:
            custom_client.close()


def _oembed_result(payload: dict, page_url: str) -> dict:
    """Преобразовать oEmbed в тот же контракт карточки, без исполнения HTML."""
    parser = _OEmbedParser()
    parser.feed(str(payload.get("html") or ""))
    parser.close()
    description = _clean_text(" ".join(parser.text_parts), 1000)
    title = _clean_text(
        payload.get("title") or payload.get("author_name") or "Пост в социальной сети",
        300,
    )
    site_name = _clean_text(payload.get("provider_name") or payload.get("site_name"), 200)
    result = _result(
        "ok",
        url=page_url,
        title=title,
        description=description,
        site_name=site_name,
    )
    image = _clean_text(payload.get("thumbnail_url") or payload.get("image_url"), 8192)
    if not image:
        # У Twitter в HTML oEmbed лежат media-фото; аватарки и иконки не берём.
        image = next(
            (
                value
                for value in parser.images
                if urlsplit(value).hostname in {"pbs.twimg.com", "video.twimg.com"}
                and "/media/" in urlsplit(value).path
            ),
            "",
        )
    if image:
        try:
            result["_imageSource"] = urljoin(page_url, image)
        except ValueError:
            pass
    return result


_IMAGE_TYPES = frozenset({"image/jpeg", "image/png", "image/webp", "image/gif"})


def _normalize_image(body: bytes, max_dimension: int) -> str:
    """Проверить изображение, убрать метаданные и вернуть небольшой JPEG data URL."""
    from PIL import Image, ImageOps, UnidentifiedImageError

    try:
        with Image.open(io.BytesIO(body)) as source:
            if source.format not in {"JPEG", "PNG", "WEBP", "GIF"}:
                raise _PreviewFailure("unsupported", "Неподдерживаемое изображение")
            if source.width * source.height > 40_000_000:
                raise _PreviewFailure("error", "Изображение слишком большое")
            source.seek(0)
            image = ImageOps.exif_transpose(source).convert("RGBA")
    except _PreviewFailure:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise _PreviewFailure("error", "Не удалось прочитать изображение") from None

    image.thumbnail((max_dimension, max_dimension), Image.Resampling.LANCZOS)
    background = Image.new("RGB", image.size, "white")
    background.paste(image, mask=image.getchannel("A"))
    output = io.BytesIO()
    background.save(output, format="JPEG", quality=82, optimize=True)
    encoded = base64.b64encode(output.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _fetch_image_data_url(
    image_url: str,
    *,
    timeout: float,
    max_bytes: int,
    max_dimension: int,
    max_redirects: int,
    deadline: float,
    transport: httpx.BaseTransport | None,
) -> str:
    """Загрузить только OG/Twitter-изображение через тот же SSRF-контур."""
    headers = {
        "User-Agent": "A-T-LinkPreview/1.0 (image metadata)",
        "Accept": "image/jpeg,image/png,image/webp,image/gif",
        "Accept-Encoding": "identity",
    }
    custom_client = (
        httpx.Client(
            transport=transport,
            timeout=timeout,
            follow_redirects=False,
            trust_env=False,
            headers=headers,
        )
        if transport is not None
        else None
    )
    current_url = image_url
    try:
        for followed in range(max_redirects + 1):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise _PreviewFailure("error", "Время предпросмотра истекло")
            target, addresses = _validate_target(current_url, timeout=remaining)
            context = (
                nullcontext(custom_client)
                if custom_client is not None
                else httpx.Client(
                    transport=_pinned_transport(target, addresses),
                    timeout=remaining,
                    follow_redirects=False,
                    trust_env=False,
                    headers=headers,
                )
            )
            with context as client:
                with client.stream("GET", target.url) as response:
                    if response.status_code in _REDIRECT_STATUSES:
                        location = response.headers.get("location")
                        if location:
                            if followed >= max_redirects:
                                raise _PreviewFailure("blocked", "Слишком много перенаправлений")
                            try:
                                current_url = urljoin(target.url, location)
                            except ValueError:
                                raise _PreviewFailure("blocked", "Недопустимый redirect") from None
                            continue
                    if not 200 <= response.status_code < 300:
                        raise _PreviewFailure("error", "Изображение недоступно")
                    content_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
                    if content_type not in _IMAGE_TYPES:
                        raise _PreviewFailure("unsupported", "Неподдерживаемое изображение")
                    body = _read_body(response, max_bytes, deadline)
            return _normalize_image(body, max_dimension)
        raise _PreviewFailure("blocked", "Слишком много перенаправлений")
    finally:
        if custom_client is not None:
            custom_client.close()


def _cache_limits() -> tuple[int, float]:
    from app.config import settings

    return (
        max(0, int(settings.link_preview_cache_size)),
        max(0.0, float(settings.link_preview_cache_ttl)),
    )


def _cache_get(key: tuple) -> dict | None:
    size, ttl = _cache_limits()
    if size <= 0 or ttl <= 0:
        return None
    now = time.monotonic()
    with _CACHE_LOCK:
        item = _CACHE.get(key)
        if item is None:
            return None
        created_at, payload = item
        if now - created_at >= ttl:
            _CACHE.pop(key, None)
            return None
        _CACHE.move_to_end(key)
        return dict(payload)


def _cache_put(key: tuple, payload: dict) -> None:
    size, ttl = _cache_limits()
    if size <= 0 or ttl <= 0:
        return
    now = time.monotonic()
    with _CACHE_LOCK:
        _CACHE[key] = (now, dict(payload))
        _CACHE.move_to_end(key)
        while len(_CACHE) > size:
            _CACHE.popitem(last=False)
        # Просроченные записи не должны занимать место до следующего get.
        for old_key, (created_at, _old_payload) in list(_CACHE.items()):
            if now - created_at >= ttl:
                _CACHE.pop(old_key, None)


def fetch_link_preview(url: str, transport: httpx.BaseTransport | None = None) -> dict:
    """Вернуть безопасные HTML-метаданные; сетевые ошибки не раскрываются.

    `transport` существует для тестов (httpx.MockTransport) и не используется
    production-маршрутом. Default transport фиксирует TCP-соединение на
    проверенных адресах DNS, поэтому повторный резолв не открывает SSRF-окно.
    """
    from app.config import settings

    if not settings.link_preview_enabled:
        return _result(
            "blocked",
            note="Предпросмотр отключён настройкой LINK_PREVIEW_ENABLED=0",
        )

    try:
        start = _parse_url(url)
    except _PreviewFailure as exc:
        return _result(exc.status, note=exc.note)

    timeout = max(0.1, float(settings.link_preview_timeout))
    max_bytes = max(1, int(settings.link_preview_max_bytes))
    max_redirects = max(0, int(settings.link_preview_max_redirects))
    image_max_bytes = max(1, int(settings.link_preview_image_max_bytes))
    image_max_dimension = max(32, int(settings.link_preview_image_max_dimension))
    cache_key = (start.url, timeout, max_bytes, max_redirects, image_max_bytes, image_max_dimension)
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    deadline = time.monotonic() + timeout
    try:
        try:
            result = _follow_redirects(
                start.url,
                timeout=timeout,
                max_bytes=max_bytes,
                max_redirects=max_redirects,
                transport=transport,
                deadline=deadline,
            )
        except _PreviewFailure as exc:
            result = _result(exc.status, note=exc.note)

        # X/Twitter и YouTube могут закрывать HTML для серверов. Официальный
        # oEmbed — только явный fallback для известной соцсети, не общий сканер.
        if result.get("status") != "ok":
            endpoint = _oembed_endpoint(start)
            if endpoint and deadline - time.monotonic() > 0.05:
                try:
                    payload = _fetch_oembed(
                        endpoint,
                        timeout=timeout,
                        max_bytes=max_bytes,
                        max_redirects=max_redirects,
                        deadline=deadline,
                        transport=transport,
                    )
                    result = _oembed_result(payload, start.url)
                except _PreviewFailure as exc:
                    logger.debug("Link preview oEmbed rejected: %s", exc.status)
                except (httpx.HTTPError, OSError, ValueError, RuntimeError):
                    logger.debug("Link preview oEmbed failed", exc_info=True)

        image_source = str(result.pop("_imageSource", "") or "")
        result.pop("_imageAlt", None)
        if result.get("status") == "ok" and image_source and deadline - time.monotonic() > 0.05:
            try:
                result["imageDataUrl"] = _fetch_image_data_url(
                    image_source,
                    timeout=timeout,
                    max_bytes=image_max_bytes,
                    max_dimension=image_max_dimension,
                    max_redirects=max_redirects,
                    deadline=deadline,
                    transport=transport,
                )
            except _PreviewFailure as exc:
                logger.debug("Link preview image rejected: %s", exc.status)
            except (httpx.HTTPError, OSError, ValueError, RuntimeError):
                logger.debug("Link preview image failed", exc_info=True)
            except Exception as exc:  # noqa: BLE001 - изображение не отменяет метаданные
                logger.debug("Link preview image failed: %s", type(exc).__name__)
    except _PreviewFailure as exc:
        return _result(exc.status, note=exc.note)
    except (httpx.HTTPError, OSError, ValueError, RuntimeError):
        # Никаких str(exc), имён хостов, адресов и путей во внешнем ответе.
        return _result("error", note="Не удалось загрузить страницу")
    except Exception as exc:  # noqa: BLE001 - пользовательский URL не должен ронять API
        logger.debug("Link preview failed: %s", type(exc).__name__)
        return _result("error", note="Не удалось загрузить страницу")

    if result.get("status") in {"ok", "unsupported"}:
        _cache_put(cache_key, result)
    return result
