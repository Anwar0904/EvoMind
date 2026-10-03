from fastapi import FastAPI

from backend.api.router import api_router

app = FastAPI(
    title="EvoMind API",
    description="Web and systems API for the EvoMind platform.",
    version="0.1.0",
)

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