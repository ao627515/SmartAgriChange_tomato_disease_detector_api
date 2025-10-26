from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
import logging
from app.config import settings
from .tomato_diseases_model_service import tomato_diseases_model_service
from fastapi import Request
from fastapi import Form

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/predict")
async def predict_with_file(image: UploadFile = File(...)):
    try:
        # Passer au service de prédiction
        return tomato_diseases_model_service.predict_with_upload_file(image)
    except Exception as e:
        logger.exception("Erreur lors de la prédiction: %s", e)
        raise HTTPException(
            status_code=500, detail="Erreur serveur lors de la prédiction"
        )


@router.post("/predict/multi")
async def predict_multiple_files(images: list[UploadFile] = File(...)):
    try:
        # Passer au service de prédiction multiple
        return tomato_diseases_model_service.predict_with_upload_files_global(images)
    except Exception as e:
        logger.exception("Erreur lors de la prédiction multiple: %s", e)
        raise HTTPException(
            status_code=500, detail="Erreur serveur lors de la prédiction multiple"
        )


@router.get("/health")
async def root():
    return {"status": "ok", "app": settings.APP_NAME}
