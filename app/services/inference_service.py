from fastapi import HTTPException, Request
from app.utils.logger import structured_logger
from ultralytics import YOLO
import torch

logger = structured_logger("yolo_inference")


async def predictor(photo, request: Request):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    weight = request.app.state.yolo_weight
    model = YOLO(weight)
    model.val()
