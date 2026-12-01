import asyncio
import threading
import uuid
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

from inference import TensorRTDetector


BASE_DIR = Path.home() / "sar-edge-scheduling"
ENGINE_DIR = BASE_DIR / "engines"

DEVICE_NAME = "orin-nx"

CONFIGS = {
    (model, resolution): ENGINE_DIR / f"yolov8{model}_{resolution}_fp16.engine"
    for model in ("n", "s", "m")
    for resolution in (320, 480, 640, 800)
}

detectors = {}
detector_locks = {}
cache_lock = threading.Lock()

app = FastAPI(title="SAR Edge Inference Server")


def get_detector(model, resolution):
    key = (model, resolution)

    if key not in CONFIGS:
        raise ValueError(f"Unsupported configuration: {key}")

    with cache_lock:
        if key not in detectors:
            engine_path = ENGINE_DIR / CONFIGS[key]

            if not engine_path.exists():
                raise FileNotFoundError(
                    f"Engine not found: {engine_path}"
                )

            print(f"Loading engine: {engine_path.name}")

            detectors[key] = TensorRTDetector(engine_path)
            detector_locks[key] = threading.Lock()

        return detectors[key], detector_locks[key]


@app.get("/health")
def health():
    return {
        "status": "online",
        "device": DEVICE_NAME,
        "available_configs": [
            {
                "model": model,
                "resolution": resolution
            }
            for model, resolution in CONFIGS
        ],
        "loaded_configs": [
            {
                "model": model,
                "resolution": resolution
            }
            for model, resolution in detectors
        ]
    }


@app.post("/infer")
async def infer(
    file: UploadFile = File(...),
    model: str = Form("n"),
    resolution: int = Form(320),
    task_id: str = Form(None)
):
    model = model.lower()

    if (model, resolution) not in CONFIGS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported configuration: {model}, {resolution}"
        )

    if file.content_type not in ("image/jpeg", "image/png", "image/webp"):
        raise HTTPException(
            status_code=415,
            detail="Unsupported image format"
        )

    image_bytes = await file.read()

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Empty image"
        )

    if len(image_bytes) > 20 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Image exceeds 20 MB limit"
        )

    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(
            status_code=400,
            detail="Could not decode image"
        )

    try:
        detector, lock = await run_in_threadpool(
            get_detector, model, resolution
        )

        def execute():
            with lock:
                return detector.infer_array(image)

        result = await run_in_threadpool(execute)

    except Exception as e:
        print(f"Inference error: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Inference failed: {str(e)}"
        )

    return {
        "task_id": task_id or str(uuid.uuid4()),
        "device": DEVICE_NAME,
        "model": model,
        "resolution": resolution,
        "image_name": file.filename,
        "image_width": result["image_width"],
        "image_height": result["image_height"],
        "inference_time_ms": result["inference_time_ms"],
        "detection_count": len(result["detections"]),
        "detections": result["detections"]
    }


@app.on_event("shutdown")
def shutdown():
    for detector in detectors.values():
        detector.close()

    detectors.clear()
    detector_locks.clear()
