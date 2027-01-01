from fastapi import HTTPException, Request, Response
from app.utils.logger import structured_logger
import onnxruntime as ort
import cv2
import numpy as np
import time
from app.api.v1.schemas import (
    TrafficLightDetection,
    TrafficLightInference,
    InferenceMetadata,
    BoundingBoxes,
)
from starlette.concurrency import run_in_threadpool

logger = structured_logger("onnx_inference")

class_map = {0: "stop", 1: "warning", 2: "go"}

max_file_size = 10 * 1024 * 1024
INPUT_SIZE = 640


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


def preprocess_letterbox(image: np.ndarray, size: int = INPUT_SIZE):
    h, w = image.shape[:2]
    scale = min(size / h, size / w)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_w = (size - new_w) / 2.0
    pad_h = (size - new_h) / 2.0

    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))

    canvas = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    blob = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
    blob = np.expand_dims(blob, axis=0)
    return blob, scale, left, top


def decode_yolo_v8_onnx(
    output: np.ndarray,
    orig_w: int,
    orig_h: int,
    scale: float,
    pad_y: float,
    pad_x: float,
    conf_threshold: float,
    iou_threshold: float,
):
    pred = np.squeeze(output, axis=0)
    if pred.shape[0] < pred.shape[1]:
        pred = pred.T
    boxes_xywh = pred[:, :4]
    class_scores = pred[:, 4:]
    num_classes = class_scores.shape[1]

    class_ids = np.argmax(class_scores, axis=1)
    scores = class_scores[np.arange(class_scores.shape[0]), class_ids]

    mask = scores >= conf_threshold
    if not np.any(mask):
        return []

    boxes_xywh = boxes_xywh[mask]
    scores = scores[mask]
    class_ids = class_ids[mask]

    x1 = boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2.00
    y1 = boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2.00
    x2 = boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2.00
    y2 = boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2.00

    x1 = np.clip((x1 - pad_x) / scale, 0.00, float(orig_w))
    y1 = np.clip((y1 - pad_y) / scale, 0.00, float(orig_h))
    x2 = np.clip((x2 - pad_x) / scale, 0.00, float(orig_w))
    y2 = np.clip((y2 - pad_y) / scale, 0.00, float(orig_h))

    boxes_xywh_cv = [
        [float(a), float(b), float(max(0.0, c - a)), float(max(0.0, d - b))]
        for a, b, c, d in zip(x1, y1, x2, y2)
    ]
    scores_list = [float(s) for s in scores]

    offset = INPUT_SIZE * 10
    boxes_for_nms = [
        [b[0] + cid * offset, b[1] + cid * offset, b[2], b[3]]
        for b, cid in zip(boxes_xywh_cv, class_ids)
    ]

    indices = cv2.dnn.NMSBoxes(
        boxes_for_nms,
        scores_list,
        score_threshold=float(conf_threshold),
        nms_threshold=float(iou_threshold),
    )

    if len(indices) == 0:
        return []

    detections: list[TrafficLightDetection] = []
    for idx in np.array(indices).flatten():
        i = int(idx)
        cid = int(class_ids[i])
        if cid >= num_classes or cid not in class_map:
            continue
        bx, by, bw, bh = boxes_xywh_cv[i]
        detections.append(
            TrafficLightDetection(
                class_id=cid,
                annotation=class_map[cid],
                confidence=float(scores[i]),
                bounding_boxes=BoundingBoxes(
                    x_min=bx,
                    y_min=by,
                    x_max=bx + bw,
                    y_max=by + bh,
                ),
            )
        )
    return detections


def run_prediction(
    request,
    session: ort.InferenceSession,
    blob: np.ndarray,
    output_name: str,
    input_name: str,
):
    lock = request.app.state.inference_lock
    with lock:
        return session.run([output_name], {input_name: blob})[0]


async def predictor(photo, request: Request, conf, iou):
    file = await file_generator(photo)
    detect_image_mime(file)
    image_bytes = np.frombuffer(file, dtype=np.uint8)
    image = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
    if image is None:
        logger.warning("Invalid or corrupted image bytes")
        raise HTTPException(status_code=400, detail="Invalid or corrupted image bytes")
    image_height, image_width, _ = image.shape
    session: ort.InferenceSession | None = getattr(
        request.app.state, "ort_runtime", None
    )
    lock = getattr(request.app.state, "inference_lock", None)
    if session is None or lock is None:
        logger.error("ONNX runtime or inference lock is not initialized")
        raise HTTPException(
            status_code=503,
            detail="Inference service is unavailable",
        )

    blob, scale, pad_x, pad_y = preprocess_letterbox(image, INPUT_SIZE)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    start = time.perf_counter()
    raw_output = await run_in_threadpool(
        run_prediction, request, session, blob, output_name, input_name
    )
    detections = decode_yolo_v8_onnx(
        output=raw_output,  # type: ignore
        orig_w=image_width,
        orig_h=image_height,
        scale=scale,
        pad_x=pad_x,
        pad_y=pad_y,
        conf_threshold=conf,
        iou_threshold=iou,
    )
    inference_ms = round((time.perf_counter() - start) * 1000, 2)
    metadata = InferenceMetadata(
        inference_ms=inference_ms,
        image_height=image_height,
        image_width=image_width,
    )
    logger.info(
        "Inference completed successfully",
        extra={
            "detection_count": len(detections),
            "image_width": image_width,
            "image_height": image_height,
            "inference_ms": inference_ms,
        },
    )
    data = TrafficLightInference(
        metadata=metadata, detection_count=len(detections), detections=detections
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
        cv2.rectangle(image, pt1, pt2, (0, 255, 0), 4)
        cv2.putText(
            image,
            f"{det.annotation}",
            text_pos,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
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
