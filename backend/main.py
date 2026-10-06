from fastapi import FastAPI

from backend.api.router import api_router
from fastapi.middleware.cors import CORSMiddleware
from backend.core.config import settings
from backend.core.http_security import SecurityHeadersMiddleware

app = FastAPI(
    title="EvoMind API",
    description="Web and systems API for the EvoMind platform.",
    version="0.1.0",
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
        "Authorization",
    ],
)

app.add_middleware(SecurityHeadersMiddleware)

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
