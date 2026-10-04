from fastapi import APIRouter

from backend.api.routes.auth import router as auth_router
from backend.api.routes.datasets import router as datasets_router
from backend.api.routes.experiments import router as experiments_router
from backend.api.routes.health import router as health_router
from backend.api.routes.projects import router as project_router


api_router = APIRouter()

api_router.include_router(
    health_router,
    tags=["Health"],
)
api_router.include_router(
    auth_router,
    tags=["Authentication"],
)
api_router.include_router(
    project_router,
    tags=["Projects"],
)
api_router.include_router(
    datasets_router,
    tags=["Datasets"],
)
api_router.include_router(
    experiments_router,
    tags=["Experiments"],
)
