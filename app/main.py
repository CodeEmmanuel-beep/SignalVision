import threading
import torch
import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from starlette.concurrency import run_in_threadpool
from ultralytics import YOLO
import kagglehub
from pathlib import Path
from app.utils.logger import structured_logger
from app.api.v1.routes import inference

logger = structured_logger("lifespan")


def _yolo_run() -> YOLO:
    downloaded = Path(
        kagglehub.model_download(
            handle="withus001/traffic-light-detection-model/pytorch/default/1",
            path="runs/detect/train/weights/best.pt",
        )
    )

    weight_path = downloaded / "best.pt" if downloaded.is_dir() else downloaded

    if not weight_path.is_file():
        raise FileNotFoundError(f"YOLO checkpoint not found: {weight_path}")

    return YOLO(str(weight_path))


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.yolo_model = await run_in_threadpool(_yolo_run)
        app.state.device = "cuda" if torch.cuda.is_available() else "cpu"
        app.state.inference_lock = threading.Lock()

        logger.info(
            "SignalVision initialized successfully",
            extra={"device": app.state.device},
        )

        yield
    finally:
        if hasattr(app.state, "yolo_model"):
            del app.state.yolo_model

        if hasattr(app.state, "inference_lock"):
            del app.state.inference_lock

        if hasattr(app.state, "device"):
            del app.state.device


app = FastAPI(title="SignalVision", version="1.0", lifespan=lifespan)

error_logger = structured_logger("middleware_error_requests")
request_logger = structured_logger("middleware_requests")


@app.middleware("http")
async def requests(request: Request, call_next):
    start = time.perf_counter()
    try:
        process = await call_next(request)
    except Exception as exc:
        duration = time.perf_counter() - start
        error_logger.exception(
            "Request processing failed",
            extra={
                "method": request.method,
                "path": request.url.path,
                "duration_seconds": round(duration, 3),
            },
        )
        raise
    duration = time.perf_counter() - start
    request_logger.info(
        "Request completed",
        extra={
            "method": request.method,
            "path": request.url.path,
            "status_code": process.status_code,
            "duration_seconds": round(duration, 3),
        },
    )
    return process


@app.get("/", include_in_schema=False)
def home():
    return {
        "message": "Welcome to SignalVision. Append /docs to the existing url address to explore the endpoints"
    }


app.include_router(inference.router)
