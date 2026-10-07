import logging
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response, JSONResponse
from urllib.parse import urlsplit
from backend.core.config import settings


logger = logging.getLogger(__name__)


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        response = None
        if request.method in {"POST", "PATCH", "PUT", "DELETE"}:
            origin = request.headers.get("origin")
            referer = request.headers.get("referer")
            if origin is None and referer:
                try:
                    parsed = urlsplit(referer)
                    origin = f"{parsed.scheme}://{parsed.netloc}"
                except ValueError:
                    origin = "invalid"
            # Protect login/logout too, including login CSRF. Originless scripts
            # are permitted only outside production; production clients send Origin.
            if (origin is not None and origin != settings.frontend_origin) or (
                origin is None and (settings.app_environment == "production"
                                   or request.headers.get("sec-fetch-site") == "cross-site")
            ):
                response = JSONResponse({"detail": "Request origin is not allowed"}, status_code=403)
        if response is None:
            try:
                response = await call_next(request)
            except Exception as exc:
                # Uvicorn would otherwise log raw tracebacks/SQL parameters.
                # Keep a safe diagnostic type; never log submitted input/secrets.
                logger.error("Unhandled API error: %s", type(exc).__name__)
                response = JSONResponse({"detail": "Internal server error"}, status_code=500)
                response.headers["Cache-Control"] = "no-store"
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault(
            "Permissions-Policy", "camera=(), microphone=(), geolocation=()",
        )
        response.headers.setdefault("Content-Security-Policy", "frame-ancestors 'none'; object-src 'none'; base-uri 'none'; form-action 'self'")
        if settings.app_environment == "production" and request.url.scheme == "https":
            response.headers.setdefault("Strict-Transport-Security", "max-age=31536000")
        # Dependency/validation failures bypass auth handlers' Response headers.
        if request.url.path.startswith(("/api/v1/auth", "/api/v1/projects", "/api/v1/research")):
            response.headers["Cache-Control"] = "no-store"
            response.headers["Pragma"] = "no-cache"
        return response
