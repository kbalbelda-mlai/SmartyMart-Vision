from decimal import Decimal
from datetime import datetime
from typing import Optional, List
from pydantic import BaseModel, Field, ConfigDict

class LoginRequest(BaseModel):
    username: str
    password: str

class LoginResponse(BaseModel):
    token: str
    username: str
    role: str
    user_id: int

class UserCreate(BaseModel):
    username: str = Field(..., min_length=1, max_length=255)
    password: str = Field(..., min_length=6)
    role: str = Field('admin', pattern='^(owner|admin)$')

class UserUpdate(BaseModel):
    username: Optional[str] = None
    password: Optional[str] = Field(None, min_length=6)
    role: Optional[str] = Field(None, pattern='^(owner|admin)$')
    is_active: Optional[bool] = None

class UserRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    user_id: int
    username: str
    role: str
    is_active: bool
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    deleted_at: Optional[datetime] = None

class ItemRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    item_id: int
    item_name: str
    item_price: Decimal
    item_ref_photo1: str
    item_ref_photo2: str
    item_ref_photo3: str
    item_confidence: float
    item_status: str
    model_status: str
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    deleted_at: Optional[datetime] = None

class ItemUpdate(BaseModel):
    item_name: Optional[str] = None
    item_price: Optional[Decimal] = Field(None, gt=0)

class TransactionLineCreate(BaseModel):
    item_id: int
    quantity: int = Field(..., ge=1)
    detection_confidence: Optional[float] = Field(None, ge=0, le=1)

class TransactionCreate(BaseModel):
    items: List[TransactionLineCreate]
    cashier_user_id: Optional[int] = None
    cashier_username: Optional[str] = None

class TransactionItemRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    transaction_item_id: int
    item_id: Optional[int]
    item_name_snapshot: str
    item_price_snapshot: Decimal
    quantity: int
    line_total: Decimal
    detection_confidence: Optional[float]

class TransactionRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    transaction_id: int
    cashier_user_id: Optional[int] = None
    cashier_username_snapshot: Optional[str] = None
    transaction_datetime: Optional[datetime]
    total_amount: Decimal
    total_item_count: int
    payment_status: str
    items: List[TransactionItemRead] = []

class HealthLogRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    log_id: int
    severity: str
    message: str
    related_item_id: Optional[int]
    created_at: Optional[datetime]
    resolved_at: Optional[datetime]


class InferenceDetection(BaseModel):
    item_id: Optional[int] = None
    item_name: str
    item_price: Optional[Decimal] = None
    confidence: float
    class_id: int
    bbox_xyxy_norm: list[float]
    passes_threshold: Optional[bool] = None
    matched_active_item: Optional[bool] = None
    debug_status: Optional[str] = None


class InferenceSettingsUpdate(BaseModel):
    confidence_threshold: Optional[float] = Field(None, ge=0.01, le=1)
    iou_threshold: Optional[float] = Field(None, ge=0.01, le=1)
    stable_detection_seconds: Optional[float] = Field(None, ge=0.1, le=10)

class InferenceFrameRequest(BaseModel):
    image_data: str
    confidence_threshold: Optional[float] = Field(None, ge=0, le=1)
    iou_threshold: Optional[float] = Field(None, ge=0, le=1)

class InferenceFrameResponse(BaseModel):
    model_available: bool
    model_path: Optional[str] = None
    confidence_threshold: float
    iou_threshold: float
    raw_probe_threshold: Optional[float] = None
    frame_width: Optional[int] = None
    frame_height: Optional[int] = None
    raw_detection_count: Optional[int] = None
    matched_detection_count: Optional[int] = None
    detections: list[InferenceDetection] = []
    debug_frame_path: Optional[str] = None
    debug_annotated_frame_path: Optional[str] = None
    message: Optional[str] = None
