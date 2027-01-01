import threading
import time
import onnxruntime as ort
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from starlette.concurrency import run_in_threadpool
from pathlib import Path
from app.utils.logger import structured_logger
from app.api.v1.routes import inference
import os
from dotenv import load_dotenv
from redis.asyncio.retry import Retry
from redis import asyncio as aioredis
from redis.backoff import ExponentialWithJitterBackoff
from redis.exceptions import ConnectionError, TimeoutError

logger = structured_logger("lifespan")
MODEL_PATH = Path("/app/models/best.onnx")


def load_ort() -> ort.InferenceSession:
    if not MODEL_PATH.exists():
        logger.error("model file not found", extra={"model_path": str(MODEL_PATH)})
        raise FileNotFoundError(f"model file not found at {MODEL_PATH}")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False

    return ort.InferenceSession(
        str(MODEL_PATH), sess_options=opts, providers=["CPUExecutionProvider"]
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_dotenv()
    redis_url = os.getenv("redis_url")
    if not redis_url:
        raise RuntimeError("redis url not configured")
    redis_client = aioredis.from_url(
        redis_url,
        decode_responses=True,
        socket_timeout=5,
        retry=Retry(ExponentialWithJitterBackoff(), 3),
        retry_on_error=[ConnectionError, TimeoutError],
    )
    await redis_client.ping()
    try:
        app.state.redis = redis_client
        app.state.ort_runtime = await run_in_threadpool(load_ort)
        app.state.inference_lock = threading.Lock()

        logger.info("SignalVision initialized successfully")
        yield
    finally:
        for attr in ("ort_runtime", "inference_lock", "device", "redis"):
            if hasattr(app.state, attr):
                delattr(app.state, attr)
        await redis_client.aclose()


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
