from fastapi import APIRouter

from backend.api.routes.auth import router as auth_router
from backend.api.routes.datasets import router as datasets_router
from backend.api.routes.experiments import router as experiments_router
from backend.api.routes.evolution import router as evolution_router
from backend.api.routes.health import router as health_router
from backend.api.routes.model_registry import router as model_registry_router
from backend.api.routes.projects import router as project_router
from backend.api.routes.research import router as research_router
from backend.api.routes.reporting import router as reporting_router
from backend.api.routes.research_configurations import (
    router as research_configurations_router,
)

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


api_router.include_router(
    research_configurations_router,
    tags=["Research Configurations"],
)
api_router.include_router(evolution_router, tags=["Evolution"])
api_router.include_router(research_router)
api_router.include_router(model_registry_router)
api_router.include_router(reporting_router)
