from fastapi import APIRouter
from backend.api.routes.health import router as health_router

api_router=APIRouter()

api_router.include_router(health_router,tags=["Health"],)
from backend.api.routes.datasets import router as datasets_router

api_router.include_router(datasets_router)

from backend.api.routes.searches import router as searches_router

api_router.include_router(searches_router)

from backend.api.routes.final_evaluation import router as final_evaluation_router

api_router.include_router(final_evaluation_router)

from backend.api.routes.model_export import router as model_export_router

api_router.include_router(model_export_router)

from backend.api.routes.predictions import router as predictions_router

api_router.include_router(predictions_router)
