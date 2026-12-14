"""FastAPI application: /health, /model/metadata, /predict, /predict/visualize, /metrics."""
from __future__ import annotations

import base64
import io
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from PIL import Image
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from backend.app.monitoring import (
    HTTP_DURATION,
    HTTP_REQUESTS,
    LATENT_READY,
    MODEL_READY,
    PREDICTIONS,
)
from backend.app.schemas import HealthResponse, ModelMetadata, PredictResponse

MAX_UPLOAD_BYTES = 10 * 1024 * 1024


def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.colorizer = None
        app.state.load_error = None
        app.state.latent_colorizer = None
        app.state.latent_load_error = None
        model_path = Path(os.getenv('MODEL_PATH', 'models/export/colorizer.onnx'))
        if model_path.is_file():
            try:
                from backend.app.inference import ONNXColorizer
                app.state.colorizer = ONNXColorizer(model_path)
            except Exception as error:
                app.state.load_error = str(error)
                logging.getLogger(__name__).exception('Unable to load the configured primary ONNX model')
        latent_path = os.getenv('LATENT_MODEL_PATH')
        if latent_path:
            try:
                from backend.app.inference import ONNXColorizer
                latent_model = ONNXColorizer(latent_path)
                if latent_model.latent_dim < 1 or not latent_model.metadata.get('latent_available'):
                    raise ValueError('Expected a verified learned latent export')
                app.state.latent_colorizer = latent_model
            except Exception as error:
                app.state.latent_load_error = str(error)
                logging.getLogger(__name__).exception('Unable to load the optional latent ONNX model')
        MODEL_READY.set(int(app.state.colorizer is not None))
        LATENT_READY.set(int(app.state.latent_colorizer is not None))
        yield

    app = FastAPI(title='COCO Colorization API', version='1.0.0',
                  description='Pix2Pix / U-Net image-to-image colorization in CIELAB',
                  lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=[
        'http://localhost:5173', 'http://127.0.0.1:5173',
        'http://localhost:3000', 'http://127.0.0.1:3000'],
        allow_credentials=False, allow_methods=['GET', 'POST'], allow_headers=['*'],
        expose_headers=['X-Inference-Latency-Ms'])

    @app.middleware('http')
    async def count_requests(request: Request, call_next):
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            # Label by route template (not raw URL) to keep metric cardinality bounded.
            route = getattr(request.scope.get('route'), 'path', 'unmatched')
            HTTP_REQUESTS.labels(request.method, route, str(status)).inc()
            HTTP_DURATION.labels(route).observe(time.perf_counter() - start)

    @app.get('/metrics', include_in_schema=False)
    async def metrics():
        MODEL_READY.set(int(app.state.colorizer is not None))
        LATENT_READY.set(int(app.state.latent_colorizer is not None))
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get('/health', response_model=HealthResponse)
    async def health():
        try:
            import torch
            gpu = torch.cuda.is_available()
        except ImportError:
            gpu = False
        ready = app.state.colorizer is not None
        MODEL_READY.set(int(ready))
        return {'status': 'ok' if ready else 'model_unavailable',
                'model_ready': ready, 'model_version': app.state.colorizer.model_version if ready else None,
                'gpu_available': gpu, 'latent_available': app.state.latent_colorizer is not None}

    @app.get('/model/metadata', response_model=ModelMetadata)
    async def model_metadata():
        model = app.state.colorizer
        if model is None:
            raise HTTPException(status_code=503, detail='Model not loaded')
        family = model.metadata.get('model_name', 'unknown')
        architecture = model.metadata.get('generator_arch', 'unet')
        return {'name': 'COCO 2017 image colorizer',
                'architecture': family if architecture == 'unet' else f'{family}/{architecture}',
                'image_size': model.size, 'colorspace': 'CIELAB', 'outputs': 'RGB PNG',
                'model_ready': True, 'validation': model.metadata.get('validation', {}),
                'latent_available': app.state.latent_colorizer is not None,
                'latent_dim': app.state.latent_colorizer.latent_dim if app.state.latent_colorizer else 0}

    async def _run(file: UploadFile, latent_alpha=None):
        if file.content_type not in {'image/png', 'image/jpeg', 'image/webp', 'image/bmp'}:
            raise HTTPException(status_code=400, detail='PNG, JPEG, WEBP or BMP required')
        contents = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(contents) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail='Upload exceeds 10 MB limit')
        model = app.state.colorizer if latent_alpha is None else app.state.latent_colorizer
        if model is None:
            raise HTTPException(status_code=503, detail='Model not loaded')
        try:
            if latent_alpha is None:
                png, latency = await run_in_threadpool(model.predict_bytes, contents)
            else:
                import numpy as np
                first = np.random.default_rng(17).standard_normal((1, model.latent_dim))
                second = np.random.default_rng(42).standard_normal((1, model.latent_dim))
                z = ((1 - latent_alpha) * first + latent_alpha * second).astype(np.float32)
                png, latency = await run_in_threadpool(model.predict_bytes, contents, z=z)
            PREDICTIONS.labels(getattr(model, 'model_version', 'unknown'),
                               str(latent_alpha is not None).lower()).inc()
            return png, latency, model
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

    @app.post('/predict', response_model=PredictResponse)
    async def predict(file: UploadFile = File(...), latent_alpha: float | None = Form(None, ge=0, le=1)):
        png, latency, model = await _run(file, latent_alpha)
        with Image.open(io.BytesIO(png)) as output:
            width, height = output.size
        return {'image_png_base64': base64.b64encode(png).decode('ascii'),
                'inference_latency_ms': latency, 'model_version': model.model_version,
                'width': width, 'height': height}

    @app.post('/predict/visualize', responses={200: {'content': {'image/png': {}}}})
    async def visualize(file: UploadFile = File(...), latent_alpha: float | None = Form(None, ge=0, le=1)):
        png, latency, _ = await _run(file, latent_alpha)
        return Response(content=png, media_type='image/png',
                        headers={'X-Inference-Latency-Ms': f'{latency:.3f}'})

    return app


app = create_app()
