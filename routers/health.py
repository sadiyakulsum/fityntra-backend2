from fastapi import APIRouter
from app.schemas import HealthResponse
from app.config import settings

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
def health_check():
    """Simple health check — verify the API is alive."""
    return HealthResponse(
        status="ok",
        version=settings.app_version,
        message=f"Welcome to {settings.app_name} API 🏋️",
    )


@router.get("/", include_in_schema=False)
def root():
    return {
        "app": settings.app_name,
        "version": settings.app_version,
        "docs": "/docs",
        "health": "/health",
        "ml_health": "/ml-health",
    }


@router.get("/ml-health", response_model=HealthResponse)
def ml_health_check():
    """Verify that ML models can be loaded. This ensures memory and paths are correct."""
    try:
        from app.services.ml_service import _load_local_rf_model, _load
        _load_local_rf_model("fitendra_rf_model.pkl")
        _load("calorie")
        return HealthResponse(
            status="ok",
            version=settings.app_version,
            message="ML Models successfully loaded into memory."
        )
    except Exception as e:
        import traceback
        return HealthResponse(
            status="error",
            version=settings.app_version,
            message=str(e) + "\\n" + traceback.format_exc()
        )
