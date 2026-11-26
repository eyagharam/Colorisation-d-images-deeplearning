"""Structured API payloads (FastAPI/Pydantic)."""
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    model_ready: bool
    model_version: str | None = None
    gpu_available: bool = False


class ModelMetadata(BaseModel):
    name: str
    architecture: str
    image_size: int
    colorspace: str
    outputs: str
    model_ready: bool
    validation: dict = Field(default_factory=dict)


class PredictResponse(BaseModel):
    image_png_base64: str
    inference_latency_ms: float = Field(ge=0)
    model_version: str
    width: int = Field(gt=0, description='Output width after EXIF orientation, in pixels')
    height: int = Field(gt=0, description='Output height after EXIF orientation, in pixels')
