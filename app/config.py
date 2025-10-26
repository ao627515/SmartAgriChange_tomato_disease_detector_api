from pydantic_settings import BaseSettings


class Settings(BaseSettings):
  MODEL_DIR: str = "./models"
  LOG_FILE: str = "./logs/app.log"
  APP_NAME: str = "CropPredictor"
  ENV: str = "development"


class Config:
  env_file = ".env" 


settings = Settings()