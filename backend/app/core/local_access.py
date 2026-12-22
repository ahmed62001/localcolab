from __future__ import annotations

from urllib.parse import urlsplit

from app.core.security import validate_host_header

_CSP = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "connect-src 'self' ws: wss:; "
    "img-src 'self' data:; "
    "font-src 'self'; "
    "object-src 'none'; "
    "base-uri 'none'; "
    "frame-ancestors 'none'; "
    "form-action 'self'"
)


def _single_header(headers: list[tuple[bytes, bytes]], name: bytes) -> tuple[bool, bytes | None]:
    """Return (valid, value). Rejects duplicate headers to avoid proxy smuggling mismatches."""
    found: bytes | None = None
    for key, value in headers:
        if key.lower() == name:
            if found is not None:
                return False, None
            found = value
    return True, found


class LocalAccessGuard:
    """Reject DNS-rebinding hosts, malformed/duplicate headers, and cross-origin browser access."""

    def __init__(self, app, allowed_hosts: set[str] | None = None) -> None:
        self.app = app
        self.allowed_hosts = {h.strip().lower() for h in (allowed_hosts or set()) if h.strip()}

    async def __call__(self, scope, receive, send) -> None:
        if scope.get("type") not in {"http", "websocket"}:
            await self.app(scope, receive, send)
            return

        raw_headers = list(scope.get("headers", []))
        host_ok, raw_host_bytes = _single_header(raw_headers, b"host")
        origin_ok, origin_bytes = _single_header(raw_headers, b"origin")
        sec_fetch_ok, sec_fetch_bytes = _single_header(raw_headers, b"sec-fetch-site")

        parsed_host = None
        if host_ok and raw_host_bytes is not None:
            parsed_host = validate_host_header(raw_host_bytes.decode("latin-1"))

        hostname, normalized_host = parsed_host if parsed_host else ("", "")

        origin_mismatch = not origin_ok
        if origin_ok and origin_bytes is not None:
            origin_text = origin_bytes.decode("latin-1").strip()
            try:
                parsed_origin = urlsplit(origin_text)
                origin_host = validate_host_header(parsed_origin.netloc)
                request_scheme = (scope.get("scheme") or "http").lower()
                if request_scheme == "ws":
                    expected_scheme = "http"
                elif request_scheme == "wss":
                    expected_scheme = "https"
                else:
                    expected_scheme = request_scheme
                origin_mismatch = (
                    parsed_origin.scheme.lower() not in {"http", "https"}
                    or parsed_origin.scheme.lower() != expected_scheme
                    or not origin_host
                    or origin_host[1] != normalized_host
                    or bool(parsed_origin.path not in ("", "/"))
                    or bool(parsed_origin.query or parsed_origin.fragment)
                )
            except ValueError:
                origin_mismatch = True

        cross_site_fetch = False
        if not sec_fetch_ok:
            cross_site_fetch = True
        elif sec_fetch_bytes is not None:
            fetch_site = sec_fetch_bytes.decode("latin-1").strip().lower()
            if fetch_site not in {"same-origin", "none"}:
                cross_site_fetch = True

        if not parsed_host or hostname not in self.allowed_hosts or origin_mismatch or cross_site_fetch:
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 1008})
                return
            body = b"LocalColab only accepts requests from configured local hosts and same-origin browser pages."
            await send({
                "type": "http.response.start",
                "status": 403,
                "headers": [
                    (b"content-type", b"text/plain; charset=utf-8"),
                    (b"content-length", str(len(body)).encode("ascii")),
                    (b"x-content-type-options", b"nosniff"),
                    (b"x-frame-options", b"DENY"),
                    (b"referrer-policy", b"no-referrer"),
                    (b"cache-control", b"no-store"),
                ],
            })
            await send({"type": "http.response.body", "body": body})
            return

        state = scope.setdefault("state", {})
        state["validated_host"] = normalized_host

        if scope["type"] == "http":
            path = scope.get("path", "")
            async def send_with_security_headers(message) -> None:
                if message["type"] == "http.response.start":
                    headers = list(message.get("headers", []))
                    existing = {k.lower() for k, _ in headers}
                    extra = [
                        (b"x-content-type-options", b"nosniff"),
                        (b"x-frame-options", b"DENY"),
                        (b"referrer-policy", b"no-referrer"),
                        (b"permissions-policy", b"camera=(), microphone=(), geolocation=()"),
                        (b"content-security-policy", _CSP.encode("ascii")),
                    ]
                    if path.startswith(("/api/", "/v1/")):
                        extra.append((b"cache-control", b"no-store"))
                    elif path == "/" or path.startswith("/assets/"):
                        extra.append((b"cache-control", b"no-cache"))
                    for k, v in extra:
                        if k not in existing:
                            headers.append((k, v))
                    message = {**message, "headers": headers}
                await send(message)

            await self.app(scope, receive, send_with_security_headers)
            return

        await self.app(scope, receive, send)
