from pydantic import BaseModel, Field, condecimal


class PredictRequest(BaseModel):
    image: str = Field(..., description="Image encodée en base64 ou URL de l'image")
