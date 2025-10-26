import os
import logging
from logging.handlers import TimedRotatingFileHandler
from .config import settings

def configure_logging():
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    # Créer le dossier si nécessaire
    log_dir = os.path.dirname(settings.LOG_FILE)
    os.makedirs(log_dir, exist_ok=True)

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(name)s - %(message)s"))

    fh = TimedRotatingFileHandler(settings.LOG_FILE, when="midnight", backupCount=30)
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(name)s - %(message)s"))

    logger.addHandler(ch)
    logger.addHandler(fh)
