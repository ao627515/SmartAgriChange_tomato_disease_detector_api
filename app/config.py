from pydantic_settings import BaseSettings


class Settings(BaseSettings):
  class Config:
    env_file = ".env" 
  MODEL_PATH: str
  CLASS_INDICES_PATH: str
  LOG_FILE: str = "logs/app.log"
  APP_NAME: str = "CropPredictor"
  ENV: str = "development"




settings = Settings()