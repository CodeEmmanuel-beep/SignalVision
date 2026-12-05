from fastapi import UploadFile, File, APIRouter

router = APIRouter(prefix="/inference", tags=["YOLO Inference"])
