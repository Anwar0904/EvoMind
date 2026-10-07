from fastapi import FastAPI

from backend.api.router import api_router
from fastapi.middleware.cors import CORSMiddleware
from backend.core.config import settings
from backend.core.http_security import SecurityHeadersMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError

api_docs_enabled = settings.api_docs_enabled
if api_docs_enabled is None:
    api_docs_enabled = settings.app_environment != "production"

app = FastAPI(
    title="EvoMind API",
    description="Web and systems API for the EvoMind platform.",
    version="0.1.0",
    docs_url="/docs" if api_docs_enabled else None,
    redoc_url="/redoc" if api_docs_enabled else None,
    openapi_url="/openapi.json" if api_docs_enabled else None,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=[
        "GET",
        "POST",
        "PATCH",
        "DELETE",
        "OPTIONS",
    ],
    allow_headers=[
        "Content-Type",
    ],
)

app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.trusted_hosts)
app.add_middleware(SecurityHeadersMiddleware)


@app.exception_handler(RequestValidationError)
async def safe_validation_error(request, exc):
    # Pydantic's default response includes submitted input (including passwords).
    return JSONResponse(status_code=422, content={"detail": [
        {"loc": list(error["loc"]), "msg": error["msg"], "type": error["type"]}
        for error in exc.errors()
    ]})


@app.exception_handler(Exception)
async def safe_internal_error(request, exc):
    return JSONResponse(status_code=500, content={"detail": "Internal server error"},
                        headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
                                 "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer",
                                 "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
                                 "Content-Security-Policy": "frame-ancestors 'none'; object-src 'none'; base-uri 'none'; form-action 'self'"})

app.include_router(
    api_router,
    prefix="/api/v1"
)

@app.get("/")
async def root() -> dict[str, str]:
    return {
        "name": "EvoMind API",
        "status": "running",
    }
