"""FastAPI application: /health, /model/metadata, /predict, /predict/visualize."""
from __future__ import annotations

import base64
import io
from contextlib import asynccontextmanager
import os
from pathlib import Path

from PIL import Image
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

from backend.app.schemas import HealthResponse, ModelMetadata, PredictResponse

MAX_UPLOAD_BYTES = 10 * 1024 * 1024


def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.colorizer = None
        app.state.load_error = None
        model_path = Path(os.getenv('MODEL_PATH', 'models/export/colorizer.onnx'))
        if model_path.is_file():
            try:
                from backend.app.inference import ONNXColorizer
                app.state.colorizer = ONNXColorizer(model_path)
            except Exception as error:
                app.state.load_error = str(error)
        yield

    app = FastAPI(title='COCO Colorization API', version='1.0.0',
                  description='Pix2Pix / U-Net image-to-image colorization in CIELAB',
                  lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=[
        'http://localhost:5173', 'http://127.0.0.1:5173',
        'http://localhost:3000', 'http://127.0.0.1:3000'],
        allow_credentials=False, allow_methods=['GET', 'POST'], allow_headers=['*'],
        expose_headers=['X-Inference-Latency-Ms'])
    @app.get('/health', response_model=HealthResponse)
    async def health():
        try:
            import torch
            gpu = torch.cuda.is_available()
        except ImportError:
            gpu = False
        ready = app.state.colorizer is not None
        return {'status': 'ok' if ready else 'model_unavailable',
                'model_ready': ready, 'model_version': app.state.colorizer.model_version if ready else None,
                'gpu_available': gpu}

    @app.get('/model/metadata', response_model=ModelMetadata)
    async def model_metadata():
        model = app.state.colorizer
        if model is None:
            raise HTTPException(status_code=503, detail='Model not loaded')
        return {'name': 'COCO 2017 image colorizer', 'architecture': model.metadata.get('model_name', 'unknown'),
                'image_size': model.size, 'colorspace': 'CIELAB', 'outputs': 'RGB PNG',
                'model_ready': True, 'validation': model.metadata.get('validation', {})}

    async def _run(file: UploadFile) -> tuple[bytes, float]:
        if file.content_type not in {'image/png', 'image/jpeg', 'image/webp', 'image/bmp'}:
            raise HTTPException(status_code=400, detail='PNG, JPEG, WEBP or BMP required')
        contents = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(contents) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail='Upload exceeds 10 MB limit')
        model = app.state.colorizer
        if model is None:
            raise HTTPException(status_code=503, detail='Model not loaded')
        try:
            return await run_in_threadpool(model.predict_bytes, contents)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

    @app.post('/predict', response_model=PredictResponse)
    async def predict(file: UploadFile = File(...)):
        png, latency = await _run(file)
        model = app.state.colorizer
        with Image.open(io.BytesIO(png)) as output:
            width, height = output.size
        return {'image_png_base64': base64.b64encode(png).decode('ascii'),
                'inference_latency_ms': latency, 'model_version': model.model_version,
                'width': width, 'height': height}

    @app.post('/predict/visualize', responses={200: {'content': {'image/png': {}}}})
    async def visualize(file: UploadFile = File(...)):
        png, latency = await _run(file)
        return Response(content=png, media_type='image/png',
                        headers={'X-Inference-Latency-Ms': f'{latency:.3f}'})

    return app


app = create_app()
