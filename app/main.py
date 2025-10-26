from fastapi import FastAPI
from contextlib import asynccontextmanager
import logging
from .logging_config import configure_logging
from .config import settings
from .routes import router
from fastapi.middleware.cors import CORSMiddleware
from .tomato_diseases_model_service import tomato_diseases_model_service

configure_logging()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("Démarrage de l'application %s", settings.APP_NAME)
    try:
        tomato_diseases_model_service.load_model()
    except Exception as e:
        logger.error("Impossible de charger les modèles au démarrage: %s", e)
    yield
    # Shutdown
    logger.info("Arrêt de l'application %s", settings.APP_NAME)


# Créer l'application en passant le lifespan
app = FastAPI(title=settings.APP_NAME, lifespan=lifespan)
app.include_router(router, prefix="/api")

origins = ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def root():
    return {"status": "ok", "app": settings.APP_NAME}
