from fastapi import HTTPException, Request, Response
from app.utils.logger import structured_logger
import torch
import cv2
import numpy as np
from ultralytics.engine.results import Results
import time
from app.api.v1.schemas import (
    TrafficLightDetection,
    TrafficLightInference,
    InferenceMetadata,
    BoundingBoxes,
)
from starlette.concurrency import run_in_threadpool

logger = structured_logger("yolo_inference")

class_map = {0: "stop", 1: "warning", 2: "go"}

max_file_size = 10 * 1024 * 1024


def detect_image_mime(data: bytes) -> str:
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"

    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"

    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"

    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"

    raise HTTPException(status_code=400, detail="invalid file content-type")


async def pre_file_generator(photo):
    total_size = 0
    if photo is None:
        raise HTTPException(status_code=400, detail="input a valid photo")
    while chunk := await photo.read(1024 * 1024):
        total_size += len(chunk)
        if total_size > max_file_size:
            logger.warning(
                "user tried uploading an image larger than the max size approved, image size attempted",
                extra={"size": total_size},
            )
            raise HTTPException(
                status_code=413, detail="File size exceeds the limit of 10MB"
            )
        yield chunk


async def file_generator(photo):
    buffer = bytearray()
    async for chunk in pre_file_generator(photo):
        buffer.extend(chunk)
    return bytes(buffer)


def run_prediction(request, model, image, conf, iou):
    lock = request.app.state.inference_lock
    device = request.app.state.device
    with lock:
        return next(
            iter(
                model.predict(
                    source=image, imgsz=640, conf=conf, iou=iou, device=device
                )
            )
        )


async def predictor(photo, request: Request, conf, iou):
    file = await file_generator(photo)
    detect_image_mime(file)
    image_bytes = np.frombuffer(file, dtype=np.uint8)
    image = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
    if image is None:
        logger.warning("Invalid or corrupted image bytes")
        raise HTTPException(status_code=400, detail="Invalid or corrupted image bytes")
    image_height, image_width, _ = image.shape
    model = getattr(request.app.state, "yolo_model", None)
    if model is None:
        logger.error("YOLO model is not initialized")
        raise HTTPException(
            status_code=503,
            detail="Inference service is unavailable",
        )
    start = time.perf_counter()
    result = await run_in_threadpool(
        lambda: run_prediction(request, model, image, conf, iou)
    )
    inference_ms = round((time.perf_counter() - start) * 1000, 2)
    metadata = InferenceMetadata(
        inference_ms=inference_ms,
        image_height=image_height,
        image_width=image_width,
    )
    if not isinstance(result, Results) or result.boxes is None:
        logger.info(
            "No detection boxes returned",
            extra={
                "result_type": type(result).__name__,
                "has_boxes": getattr(result, "boxes", None) is not None,
                "image_width": image_width,
                "image_height": image_height,
                "inference_ms": inference_ms,
            },
        )
        empty_data = TrafficLightInference(
            metadata=metadata,
            detection_count=0,
            detections=[],
        )
        return image, empty_data
    boxes = result.boxes
    detections: list[TrafficLightDetection] = []
    for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()  # type: ignore
        confidence = float(box.conf[0].item())
        class_id = int(box.cls[0].item())
        annotation = class_map[class_id]
        detection = TrafficLightDetection(
            class_id=class_id,
            annotation=annotation,
            confidence=confidence,
            bounding_boxes=BoundingBoxes(x_min=x1, x_max=x2, y_min=y1, y_max=y2),
        )
        detections.append(detection)
    logger.info(
        "Inference completed successfully",
        extra={
            "detection_count": len(boxes),
            "image_width": image_width,
            "image_height": image_height,
            "inference_ms": inference_ms,
            "result_type": type(result).__name__,
            "has_boxes": getattr(result, "boxes", None) is not None,
            "boxes": result.boxes,
            "image_width": image_width,
            "image_height": image_height,
        },
    )
    data = TrafficLightInference(
        metadata=metadata, detection_count=len(boxes), detections=detections
    )
    return image, data


async def infer_json(request: Request, photo, conf, iou):
    _, payload = await predictor(photo, request, conf, iou)
    return payload


async def infer_image(
    request: Request,
    photo,
    conf,
    iou,
):
    image, payload = await predictor(photo, request, conf, iou)

    for det in payload.detections:
        pt1 = (int(det.bounding_boxes.x_min), int(det.bounding_boxes.y_min))
        pt2 = (int(det.bounding_boxes.x_max), int(det.bounding_boxes.y_max))
        text_pos = (
            int(det.bounding_boxes.x_min),
            max(int(det.bounding_boxes.y_min) - 10, 25),
        )
        cv2.rectangle(image, pt1, pt2, (0, 255, 0), 2)
        cv2.putText(
            image,
            f"{det.annotation}",
            text_pos,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2,
        )

    success, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not success:
        logger.warning(
            "failed to encode annotated image",
            extra={"shape": image.shape, "dtype": str(image.dtype)},
        )
        raise HTTPException(status_code=500, detail="Failed to encode annotated image")

    return Response(content=buffer.tobytes(), media_type="image/jpeg")
