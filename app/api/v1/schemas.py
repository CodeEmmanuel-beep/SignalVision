from pydantic import BaseModel, model_validator, Field


class BoundingBoxes(BaseModel):
    x_min: float
    x_max: float
    y_min: float
    y_max: float

    @model_validator(mode="after")
    def validate_boxes(self):
        if (
            self.x_min < 0
            or self.y_min < 0
            or self.x_max <= self.x_min
            or self.y_max <= self.y_min
        ):
            raise ValueError("Invalid bounding box coordinates")
        return self


class TrafficLightDetection(BaseModel):
    class_id: int = Field(ge=0, le=2)
    annotation: str
    confidence: float = Field(ge=0, le=1)
    bounding_boxes: BoundingBoxes


class InferenceMetadata(BaseModel):
    model_name: str = "YOLO26s"
    inference_ms: float = Field(ge=0)
    image_width: int = Field(gt=0)
    image_height: int = Field(gt=0)


class TrafficLightInference(BaseModel):
    status: str = "success"
    metadata: InferenceMetadata
    detection_count: int
    detections: list[TrafficLightDetection] = Field(default_factory=list)
