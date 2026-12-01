"""Безопасный явный предпросмотр ссылок: только MockTransport, без сети."""

import gzip
import json
import socket
import ssl
import threading
import time
import zlib

import httpx
import httpcore
import pytest

from app.config import settings
from app.schemas import LinkPreviewResponse
from app.services import link_preview

PUBLIC_IPV4 = "93.184.216.34"
PUBLIC_IPV6 = "2606:4700:4700::1111"

_DNS = {
    "example.com": [PUBLIC_IPV4],
    "x.com": [PUBLIC_IPV4],
    "twitter.com": [PUBLIC_IPV4],
    "youtube.com": [PUBLIC_IPV4],
    "www.youtube.com": [PUBLIC_IPV4],
    "youtu.be": [PUBLIC_IPV4],
    "other.example": ["8.8.8.8"],
    "publish.twitter.com": ["199.59.148.0"],
    "www.youtube.com": ["142.250.190.46"],
    "pbs.twimg.com": ["199.59.148.0"],
    "i.ytimg.com": ["142.250.190.46"],
    "v6.example": [PUBLIC_IPV6],
    "private.example": ["10.0.0.7"],
    "loopback.example": ["127.0.0.1"],
    "mixed.example": [PUBLIC_IPV4, "192.168.1.2"],
    "127.1": ["127.0.0.1"],
    "2130706433": ["127.0.0.1"],
    "0x7f000001": ["127.0.0.1"],
}


@pytest.fixture(autouse=True)
def _offline_dns_and_clean_cache(monkeypatch):
    """Ни один тест не обращается к реальному DNS или HTTP."""
    link_preview.clear_cache()
    monkeypatch.setattr(settings, "link_preview_enabled", True)
    monkeypatch.setattr(settings, "link_preview_timeout", 5.0)
    monkeypatch.setattr(settings, "link_preview_max_bytes", 524288)
    monkeypatch.setattr(settings, "link_preview_max_redirects", 3)
    monkeypatch.setattr(settings, "link_preview_cache_size", 100)
    monkeypatch.setattr(settings, "link_preview_cache_ttl", 3600)
    monkeypatch.setattr(settings, "link_preview_image_max_bytes", 1048576)
    monkeypatch.setattr(settings, "link_preview_image_max_dimension", 1200)
    dns_calls = []

    def fake_getaddrinfo(host, port, family=0, type=0, proto=0):
        dns_calls.append(host)
        addresses = _DNS.get(host)
        if addresses is None:
            raise socket.gaierror("offline test DNS")
        records = []
        for address in addresses:
            family_value = socket.AF_INET6 if ":" in address else socket.AF_INET
            sockaddr = (address, port, 0, 0) if ":" in address else (address, port)
            records.append((family_value, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", sockaddr))
        return records

    monkeypatch.setattr(link_preview.socket, "getaddrinfo", fake_getaddrinfo)
    yield dns_calls
    link_preview.clear_cache()


def _response(request, body=b"", *, status=200, content_type="text/html; charset=utf-8", headers=None, stream=None):
    response_headers = {"content-type": content_type}
    response_headers.update(headers or {})
    return httpx.Response(
        status,
        headers=response_headers,
        stream=stream if stream is not None else httpx.ByteStream(body),
        request=request,
    )


def _metadata_transport(calls=None):
    def handler(request):
        if calls is not None:
            calls.append(str(request.url))
        return _response(
            request,
            b"""<!doctype html><html><head>
            <title>  Fallback   title </title>
            <meta property="og:title" content="  OG &amp; Title  ">
            <meta property="og:description" content=" Description\n with   spaces ">
            <meta property="og:site_name" content=" Example Site ">
            <meta name="twitter:title" content="Twitter title">
            <meta name="twitter:description" content="Twitter description">
            <meta name="description" content="Normal description">
            <link rel="icon" href="https://other.example/favicon.ico">
            <script>fetch('https://other.example/track')</script>
            </head><body><img src="https://other.example/image.png"></body></html>""",
        )

    return httpx.MockTransport(handler)


def test_html_metadata_parsing_without_og_image():
    calls = []
    result = link_preview.fetch_link_preview(
        "https://example.com/page?q=1#fragment", transport=_metadata_transport(calls)
    )
    assert result == {
        "status": "ok",
        "url": "https://example.com/page?q=1",
        "title": "OG & Title",
        "description": "Description with spaces",
        "siteName": "Example Site",
        "imageDataUrl": "",
        "note": "",
    }
    assert calls == ["https://example.com/page?q=1"]
    # Favicon, script src и img src не загружаются и не возвращаются.
    assert set(result) == {"status", "url", "title", "description", "siteName", "imageDataUrl", "note"}
    LinkPreviewResponse(**result)


def test_og_image_is_fetched_validated_and_returned_as_data_url():
    from io import BytesIO

    from PIL import Image

    image_buffer = BytesIO()
    Image.new("RGB", (4, 3), (255, 0, 0)).save(image_buffer, format="PNG")
    image_body = image_buffer.getvalue()
    calls = []
    html = b'''<html><head>
      <meta property="og:title" content="Social post">
      <meta property="og:image" content="https://other.example/preview.png">
      </head></html>'''

    def handler(request):
        calls.append(str(request.url))
        if str(request.url) == "https://example.com/post":
            return _response(request, html)
        if str(request.url) == "https://other.example/preview.png":
            return _response(request, image_body, content_type="image/png")
        raise AssertionError(f"Unexpected preview request: {request.url}")

    result = link_preview.fetch_link_preview(
        "https://example.com/post", transport=httpx.MockTransport(handler)
    )

    assert result["status"] == "ok"
    assert result["title"] == "Social post"
    assert result["imageDataUrl"].startswith("data:image/jpeg;base64,")
    assert calls == ["https://example.com/post", "https://other.example/preview.png"]
    LinkPreviewResponse(**result)


def test_private_og_image_is_not_requested_but_metadata_remains():
    calls = []
    html = b'''<html><head><meta property="og:title" content="Safe title">
      <meta property="og:image" content="http://127.0.0.1/private.png">
      </head></html>'''
    result = link_preview.fetch_link_preview(
        "https://example.com/post",
        transport=httpx.MockTransport(lambda request: calls.append(str(request.url)) or _response(request, html)),
    )

    assert result["status"] == "ok"
    assert result["title"] == "Safe title"
    assert result["imageDataUrl"] == ""
    assert calls == ["https://example.com/post"]


def test_twitter_oembed_fallback_extracts_post_and_media_without_scripts():
    from io import BytesIO

    from PIL import Image

    image_buffer = BytesIO()
    Image.new("RGB", (4, 3), (0, 128, 255)).save(image_buffer, format="PNG")
    image_body = image_buffer.getvalue()
    calls = []
    oembed = json.dumps({
        "author_name": "AI Screening",
        "provider_name": "X",
        "html": "<blockquote><p>Tweet text</p><img src='https://pbs.twimg.com/media/abc.jpg'></blockquote><script>alert(1)</script>",
    }).encode()

    def handler(request):
        url = str(request.url)
        calls.append(url)
        if url.startswith("https://x.com/AI_Screening/status/"):
            return _response(request, b"blocked", status=403)
        if url.startswith("https://publish.twitter.com/oembed?"):
            return _response(request, oembed, content_type="application/json")
        if url == "https://pbs.twimg.com/media/abc.jpg":
            return _response(request, image_body, content_type="image/jpeg")
        raise AssertionError(f"Unexpected oEmbed request: {url}")

    result = link_preview.fetch_link_preview(
        "https://x.com/AI_Screening/status/123",
        transport=httpx.MockTransport(handler),
    )

    assert result["status"] == "ok"
    assert result["title"] == "AI Screening"
    assert result["description"] == "Tweet text"
    assert result["siteName"] == "X"
    assert result["imageDataUrl"].startswith("data:image/jpeg;base64,")
    assert calls[0].startswith("https://x.com/AI_Screening/status/123")
    assert calls[1].startswith("https://publish.twitter.com/oembed?")
    assert calls[2] == "https://pbs.twimg.com/media/abc.jpg"


def test_youtube_oembed_thumbnail_is_used_when_html_is_unavailable():
    from io import BytesIO

    from PIL import Image

    image_buffer = BytesIO()
    Image.new("RGB", (4, 3), (255, 0, 0)).save(image_buffer, format="PNG")
    oembed = json.dumps({
        "title": "Video title",
        "provider_name": "YouTube",
        "thumbnail_url": "https://i.ytimg.com/vi/abc/hqdefault.jpg",
    }).encode()
    calls = []

    def handler(request):
        url = str(request.url)
        calls.append(url)
        if url.startswith("https://www.youtube.com/watch?"):
            return _response(request, b"blocked", status=403)
        if url.startswith("https://www.youtube.com/oembed?"):
            return _response(request, oembed, content_type="application/json")
        if url == "https://i.ytimg.com/vi/abc/hqdefault.jpg":
            return _response(request, image_buffer.getvalue(), content_type="image/jpeg")
        raise AssertionError(f"Unexpected YouTube oEmbed request: {url}")

    result = link_preview.fetch_link_preview(
        "https://www.youtube.com/watch?v=abc",
        transport=httpx.MockTransport(handler),
    )

    assert result["status"] == "ok"
    assert result["title"] == "Video title"
    assert result["siteName"] == "YouTube"
    assert result["imageDataUrl"].startswith("data:image/jpeg;base64,")
    assert calls[-1] == "https://i.ytimg.com/vi/abc/hqdefault.jpg"


def test_twitter_and_normal_description_fallbacks():
    html = b"""<html><head><title> Plain &amp; title </title>
      <meta name="twitter:title" content=" ignored because title exists ">
      <meta name="twitter:description" content=" Twitter description ">
      <meta name="twitter:site" content="@example">
      <meta name="description" content="normal"></head></html>"""
    result = link_preview.fetch_link_preview(
        "https://example.com/",
        transport=httpx.MockTransport(lambda request: _response(request, html)),
    )
    assert result["title"] == "Plain & title"
    assert result["description"] == "Twitter description"
    assert result["siteName"] == "@example"


def test_twitter_title_is_used_when_html_title_is_missing():
    html = b'<html><head><meta name="twitter:title" content="Twitter only"></head></html>'
    result = link_preview.fetch_link_preview(
        "https://example.com/",
        transport=httpx.MockTransport(lambda request: _response(request, html)),
    )
    assert result["title"] == "Twitter only"


def test_xhtml_and_document_charset_are_supported():
    title = "Заголовок в кодировке".encode("windows-1251")
    html = (
        b'<html><head><meta charset="windows-1251"><title>'
        + title
        + b'</title></head><body/></html>'
    )
    result = link_preview.fetch_link_preview(
        "https://example.com/",
        transport=httpx.MockTransport(
            lambda request: _response(
                request, html, content_type="application/xhtml+xml"
            )
        ),
    )
    assert result["status"] == "ok"
    assert result["title"] == "Заголовок в кодировке"


def test_metadata_is_stripped_and_capped():
    html = (
        "<html><head>"
        f'<meta property="og:title" content="  {"T" * 400}  ">'
        f'<meta property="og:description" content="  {"D" * 1200}  ">'
        f'<meta property="og:site_name" content="  {"S" * 300}  ">'
        "</head></html>"
    ).encode()
    result = link_preview.fetch_link_preview(
        "https://example.com/",
        transport=httpx.MockTransport(lambda request: _response(request, html)),
    )
    assert result["title"] == "T" * 300
    assert result["description"] == "D" * 1000
    assert result["siteName"] == "S" * 200


@pytest.mark.parametrize("content_type", ["application/json", "image/png", "text/plain", ""])
def test_non_html_is_unsupported(content_type):
    calls = []

    def handler(request):
        calls.append(str(request.url))
        return _response(request, b'{"title":"not html"}', content_type=content_type)

    result = link_preview.fetch_link_preview(
        "https://example.com/data", transport=httpx.MockTransport(handler)
    )
    assert result["status"] == "unsupported"
    assert result["url"] == "https://example.com/data"
    assert result["title"] == result["description"] == result["siteName"] == ""
    assert len(calls) == 1


@pytest.mark.parametrize(
    "url",
    [
        "ftp://example.com/file",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "//example.com/path",
        "https://user:pass@example.com/",
        "https://@example.com/",
        "https://example.com:8080/",
        "https://example.com:not-a-port/",
        "https://example.com:65536/",
        "https://example.com\\@127.0.0.1/",
        "https://example.com/\r\nHost: localhost",
        "https://[::1",
    ],
)
def test_unsupported_urls_credentials_and_ports_are_blocked(url):
    calls = []
    result = link_preview.fetch_link_preview(
        url, transport=httpx.MockTransport(lambda request: calls.append(request))
    )
    assert result["status"] == "blocked"
    assert result["url"] == ""
    assert calls == []


@pytest.mark.parametrize(
    "host",
    [
        "localhost",
        "LOCALHOST.",
        "api.localhost",
        "printer.local",
        "foo。local",
        "127.0.0.1",
        "127.1",
        "2130706433",
        "0x7f000001",
        "10.0.0.1",
        "172.16.0.1",
        "192.168.1.1",
        "169.254.169.254",
        "0.0.0.0",
        "100.64.0.1",
        "224.0.0.1",
        "240.0.0.1",
        "[::1]",
        "[::]",
        "[fe80::1]",
        "[fc00::1]",
        "[ff02::1]",
        "[::ffff:127.0.0.1]",
    ],
)
def test_local_private_reserved_and_ipv6_addresses_are_blocked(host):
    calls = []
    result = link_preview.fetch_link_preview(
        f"http://{host}/",
        transport=httpx.MockTransport(lambda request: calls.append(request)),
    )
    assert result["status"] == "blocked"
    assert calls == []


@pytest.mark.parametrize("host", ["private.example", "loopback.example", "mixed.example"])
def test_every_dns_answer_must_be_public(host):
    calls = []
    result = link_preview.fetch_link_preview(
        f"https://{host}/",
        transport=httpx.MockTransport(lambda request: calls.append(request)),
    )
    assert result["status"] == "blocked"
    assert calls == []


def test_local_names_are_rejected_before_dns(_offline_dns_and_clean_cache):
    result = link_preview.fetch_link_preview(
        "http://localhost/",
        transport=httpx.MockTransport(lambda request: pytest.fail("must not fetch")),
    )
    assert result["status"] == "blocked"
    assert _offline_dns_and_clean_cache == []


def test_dns_failure_has_safe_error_note():
    result = link_preview.fetch_link_preview(
        "https://missing.example/",
        transport=httpx.MockTransport(lambda request: pytest.fail("must not fetch")),
    )
    assert result["status"] == "error"
    assert result["note"] == "Не удалось проверить адрес страницы"
    assert "offline test DNS" not in str(result)


def test_dns_timeout_is_bounded_and_does_not_fetch(monkeypatch):
    monkeypatch.setattr(settings, "link_preview_timeout", 0.05)
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def slow_dns(*args, **kwargs):
        started.set()
        release.wait(2)
        finished.set()
        raise socket.gaierror("slow DNS")

    monkeypatch.setattr(link_preview.socket, "getaddrinfo", slow_dns)
    calls = []
    started_at = time.monotonic()
    try:
        result = link_preview.fetch_link_preview(
            "https://example.com/",
            transport=httpx.MockTransport(lambda request: calls.append(request)),
        )
    finally:
        release.set()
        assert started.wait(1)
        assert finished.wait(1)
    assert time.monotonic() - started_at < 0.5
    assert result["status"] == "error"
    assert result["note"] == "Не удалось проверить адрес страницы"
    assert calls == []


def test_relative_redirect_resolves_final_url():
    calls = []

    def handler(request):
        calls.append(str(request.url))
        if str(request.url).endswith("/old"):
            return _response(request, status=302, headers={"location": "/new"})
        return _response(request, b"<title>Final</title>")

    result = link_preview.fetch_link_preview(
        "https://example.com/old", transport=httpx.MockTransport(handler)
    )
    assert result["status"] == "ok"
    assert result["url"] == "https://example.com/new"
    assert result["title"] == "Final"
    assert calls == ["https://example.com/old", "https://example.com/new"]


def test_absolute_redirect_host_is_resolved_and_validated():
    calls = []

    def handler(request):
        calls.append(str(request.url))
        if request.url.host == "example.com":
            return _response(
                request, status=307, headers={"location": "https://other.example/final"}
            )
        return _response(request, b"<title>Other</title>")

    result = link_preview.fetch_link_preview(
        "https://example.com/start", transport=httpx.MockTransport(handler)
    )
    assert result["status"] == "ok"
    assert result["url"] == "https://other.example/final"
    assert calls == ["https://example.com/start", "https://other.example/final"]


@pytest.mark.parametrize(
    "location",
    [
        "http://127.0.0.1/",
        "http://localhost/",
        "http://private.example/",
        "http://user:pass@other.example/",
        "ftp://other.example/",
        "http://other.example:8080/",
    ],
)
def test_each_redirect_is_validated_before_fetch(location):
    calls = []

    def handler(request):
        calls.append(str(request.url))
        return _response(request, status=302, headers={"location": location})

    result = link_preview.fetch_link_preview(
        "https://example.com/start", transport=httpx.MockTransport(handler)
    )
    assert result["status"] == "blocked"
    assert calls == ["https://example.com/start"]


def test_redirect_limit_is_manual_and_configurable(monkeypatch):
    monkeypatch.setattr(settings, "link_preview_max_redirects", 2)
    calls = []

    def handler(request):
        calls.append(str(request.url))
        return _response(
            request,
            status=302,
            headers={"location": f"https://example.com/hop/{len(calls) + 1}"},
        )

    result = link_preview.fetch_link_preview(
        "https://example.com/hop/1", transport=httpx.MockTransport(handler)
    )
    assert result["status"] == "blocked"
    assert result["note"] == "Слишком много перенаправлений"
    assert len(calls) == 3


class _ChunkStream(httpx.SyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks
        self.read_chunks = 0

    def __iter__(self):
        for chunk in self.chunks:
            self.read_chunks += 1
            yield chunk

    def close(self):
        pass


def test_html_uses_head_even_when_declared_page_is_large(monkeypatch):
    monkeypatch.setattr(settings, "link_preview_max_bytes", 64)
    head = b"<html><head><title>Small head</title></head>"
    stream = _ChunkStream([head, b"x" * 1000])
    result = link_preview.fetch_link_preview(
        "https://example.com/",
        transport=httpx.MockTransport(
            lambda request: _response(
                request, stream=stream, headers={"content-length": "1065"}
            )
        ),
    )
    assert result["status"] == "ok"
    assert result["title"] == "Small head"
    assert stream.read_chunks == 1


def test_streamed_size_cap_stops_after_limit(monkeypatch):
    monkeypatch.setattr(settings, "link_preview_max_bytes", 64)
    stream = _ChunkStream([b"x" * 32, b"x" * 32, b"x" * 32])
    result = link_preview.fetch_link_preview(
        "https://example.com/",
        transport=httpx.MockTransport(lambda request: _response(request, stream=stream)),
    )
    assert result["status"] == "error"
    assert result["note"] == "Страница превышает лимит размера"
    assert stream.read_chunks == 3


def test_gzip_body_has_same_decoded_limit_and_parses(monkeypatch):
    monkeypatch.setattr(settings, "link_preview_max_bytes", 1024)
    body = gzip.compress(b"<html><head><title>Compressed</title></head></html>")
    result = link_preview.fetch_link_preview(
        "https://example.com/",
        transport=httpx.MockTransport(
            lambda request: _response(
                request, body, headers={"content-encoding": "gzip"}
            )
        ),
    )
    assert result["status"] == "ok"
    assert result["title"] == "Compressed"


def test_gzip_zip_bomb_is_rejected(monkeypatch):
    monkeypatch.setattr(settings, "link_preview_max_bytes", 128)
    body = gzip.compress(b"x" * 4096)
    result = link_preview.fetch_link_preview(
        "https://example.com/",
        transport=httpx.MockTransport(
            lambda request: _response(
                request, body, headers={"content-encoding": "gzip"}
            )
        ),
    )
    assert result["status"] == "error"
    assert result["note"] == "Страница превышает лимит размера"


def test_raw_deflate_body_is_supported():
    compressor = zlib.compressobj(wbits=-zlib.MAX_WBITS)
    body = compressor.compress(b"<title>Deflate</title>") + compressor.flush()
    result = link_preview.fetch_link_preview(
        "https://example.com/",
        transport=httpx.MockTransport(
            lambda request: _response(
                request, body, headers={"content-encoding": "deflate"}
            )
        ),
    )
    assert result["status"] == "ok"
    assert result["title"] == "Deflate"


def test_disabled_setting_blocks_without_dns_or_http(monkeypatch, _offline_dns_and_clean_cache):
    monkeypatch.setattr(settings, "link_preview_enabled", False)
    result = link_preview.fetch_link_preview(
        "https://example.com/",
        transport=httpx.MockTransport(lambda request: pytest.fail("must not fetch")),
    )
    assert result["status"] == "blocked"
    assert "LINK_PREVIEW_ENABLED=0" in result["note"]
    assert _offline_dns_and_clean_cache == []


def test_success_is_cached_and_returned_as_a_copy():
    calls = []

    def handler(request):
        calls.append(str(request.url))
        return _response(request, b"<title>Cached</title>")

    transport = httpx.MockTransport(handler)
    first = link_preview.fetch_link_preview("https://example.com/", transport=transport)
    first["title"] = "mutated by caller"
    second = link_preview.fetch_link_preview("https://example.com/", transport=transport)
    assert second["title"] == "Cached"
    assert len(calls) == 1


def test_cache_ttl_expiry_refetches(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(link_preview.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(settings, "link_preview_cache_ttl", 10)
    calls = []

    def handler(request):
        calls.append(str(request.url))
        return _response(request, b"<title>TTL</title>")

    transport = httpx.MockTransport(handler)
    link_preview.fetch_link_preview("https://example.com/", transport=transport)
    clock[0] = 109.9
    link_preview.fetch_link_preview("https://example.com/", transport=transport)
    assert len(calls) == 1
    clock[0] = 110.0
    link_preview.fetch_link_preview("https://example.com/", transport=transport)
    assert len(calls) == 2


def test_cache_size_evicts_least_recently_used(monkeypatch):
    monkeypatch.setattr(settings, "link_preview_cache_size", 1)
    calls = []

    def handler(request):
        calls.append(str(request.url))
        return _response(request, b"<title>LRU</title>")

    transport = httpx.MockTransport(handler)
    link_preview.fetch_link_preview("https://example.com/a", transport=transport)
    link_preview.fetch_link_preview("https://example.com/b", transport=transport)
    link_preview.fetch_link_preview("https://example.com/a", transport=transport)
    assert calls.count("https://example.com/a") == 2
    assert calls.count("https://example.com/b") == 1


def test_network_exceptions_do_not_leak_internal_details():
    def handler(request):
        raise httpx.ConnectError(
            "secret internal detail 10.0.0.1", request=request
        )

    result = link_preview.fetch_link_preview(
        "https://example.com/", transport=httpx.MockTransport(handler)
    )
    assert result["status"] == "error"
    assert result["note"] == "Не удалось загрузить страницу"
    assert "secret" not in str(result)
    assert "10.0.0.1" not in str(result)


def test_http_error_status_is_safe():
    result = link_preview.fetch_link_preview(
        "https://example.com/",
        transport=httpx.MockTransport(lambda request: _response(request, status=500)),
    )
    assert result["status"] == "error"
    assert result["note"] == "Страница недоступна"


def test_default_transport_pins_every_validated_address(monkeypatch):
    """Production path создаёт pinned transport после проверки всех адресов."""
    from app.services import link_preview as module

    built = []

    def recording_factory(target, addresses):
        built.append((target.host, addresses))
        return _metadata_transport()

    monkeypatch.setattr(module, "_pinned_transport", recording_factory)
    result = module.fetch_link_preview("https://example.com/")
    assert result["status"] == "ok"
    assert built == [("example.com", (PUBLIC_IPV4,))]

    # Сам backend соединяется с литеральным IP, а не с исходным hostname.
    connected = []
    real_connect = module.httpcore.SyncBackend.connect_tcp

    def fake_connect(self, host, port, timeout=None, local_address=None, socket_options=None):
        connected.append(host)
        return object()

    monkeypatch.setattr(module.httpcore.SyncBackend, "connect_tcp", fake_connect)
    try:
        backend = module._PinnedNetworkBackend("example.com", (PUBLIC_IPV4,))
        backend.connect_tcp("example.com", 443, timeout=1)
    finally:
        monkeypatch.setattr(module.httpcore.SyncBackend, "connect_tcp", real_connect)
    assert connected == [PUBLIC_IPV4]


def test_real_pinned_transport_uses_validated_ip_backend():
    target = link_preview._parse_url("https://example.com/")
    transport = link_preview._pinned_transport(target, (PUBLIC_IPV4,))
    try:
        backend = transport._pool._network_backend
        assert isinstance(backend, link_preview._PinnedNetworkBackend)
        assert isinstance(backend, httpcore.SyncBackend)
        assert backend._addresses == (PUBLIC_IPV4,)
        assert transport._pool._ssl_context.verify_mode == ssl.CERT_REQUIRED
    finally:
        transport.close()


def test_public_ipv6_literal_can_be_previewed():
    result = link_preview.fetch_link_preview(
        f"https://[{PUBLIC_IPV6}]/",
        transport=httpx.MockTransport(
            lambda request: _response(request, b"<title>IPv6</title>")
        ),
    )
    assert result["status"] == "ok"
    assert result["title"] == "IPv6"


def test_http_port_80_is_allowed():
    result = link_preview.fetch_link_preview(
        "http://example.com/",
        transport=httpx.MockTransport(
            lambda request: _response(request, b"<title>HTTP</title>")
        ),
    )
    assert result["status"] == "ok"
    assert result["url"] == "http://example.com/"


def test_cache_is_safe_for_parallel_missers():
    from concurrent.futures import ThreadPoolExecutor

    calls = []

    def handler(request):
        calls.append(str(request.url))
        return _response(request, b"<title>Parallel</title>")

    transport = httpx.MockTransport(handler)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(
            pool.map(
                lambda _: link_preview.fetch_link_preview(
                    "https://example.com/", transport=transport
                ),
                range(16),
            )
        )
    assert all(item["status"] == "ok" and item["title"] == "Parallel" for item in results)
    assert len(link_preview._CACHE) == 1
    before = len(calls)
    link_preview.fetch_link_preview("https://example.com/", transport=transport)
    assert len(calls) == before


def test_route_returns_schema_and_runs_fetch_off_event_loop(client, monkeypatch):
    caller_thread = threading.get_ident()
    captured = {}

    def fake_fetch(url):
        captured["thread"] = threading.get_ident()
        captured["url"] = url
        return {
            "status": "ok",
            "url": url,
            "title": "Card",
            "description": "",
            "siteName": "Example",
            "note": "",
        }

    monkeypatch.setattr(link_preview, "fetch_link_preview", fake_fetch)
    response = client.post("/telegram/link-preview", json={"url": "https://example.com/"})
    assert response.status_code == 200
    assert response.json()["title"] == "Card"
    assert captured["url"] == "https://example.com/"
    assert captured["thread"] != caller_thread


def test_route_disabled_setting_never_fetches(client, monkeypatch):
    monkeypatch.setattr(settings, "link_preview_enabled", False)
    response = client.post("/telegram/link-preview", json={"url": "https://example.com/"})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "blocked"
    assert "LINK_PREVIEW_ENABLED=0" in body["note"]


def test_route_rejects_empty_url(client):
    response = client.post("/telegram/link-preview", json={"url": ""})
    assert response.status_code == 422
