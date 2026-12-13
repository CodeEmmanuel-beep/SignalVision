from fastapi import UploadFile, File, APIRouter, Request, Query, Depends
from app.services.inference_service import infer_json, infer_image
from app.utils.redis import inference_rate_limit

router = APIRouter(prefix="/inference", tags=["YOLO Inference"])


@router.post("/json_metadata", dependencies=[Depends(inference_rate_limit)])
async def pipeline(
    request: Request,
    photo: UploadFile = File(...),
    conf: float = Query(0.25, ge=0.10, le=0.70),
    iou: float = Query(0.6, ge=0.45, le=0.70),
):
    return await infer_json(request=request, photo=photo, conf=conf, iou=iou)


@router.post("/annotated_image", dependencies=[Depends(inference_rate_limit)])
async def annotated_photo(
    request: Request,
    photo: UploadFile = File(...),
    conf: float = Query(0.25, ge=0.10, le=0.70),
    iou: float = Query(0.6, ge=0.45, le=0.70),
):
    return await infer_image(request=request, photo=photo, conf=conf, iou=iou)
