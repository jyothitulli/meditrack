"""
Pydantic request/response schemas for the MediTrack REST API (100% Milestone).
"""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    service: str = "MediTrack Early Warning API"
    version: str = "1.0.0"
    models_loaded: Dict[str, bool]
    snapshot_loaded: bool


class PredictionRequest(BaseModel):
    model_type: str = Field(default="calibrated", pattern="^(calibrated|gbm|baseline)$")
    hf_pk: Optional[int] = None
    productID: Optional[int] = None
    name1: Optional[str] = "Essential Medicine"
    district: Optional[str] = "National"
    facility_type: Optional[str] = "Health Facility"
    current_stock: float = Field(..., ge=0.0)
    open_balance: float = Field(..., ge=0.0)
    current_consumption: float = Field(..., ge=0.0)
    current_received: float = Field(..., ge=0.0)
    current_stockout: int = Field(..., ge=0, le=1)
    consumption_roll3_mean: float = Field(..., ge=0.0)
    consumption_roll6_mean: float = Field(..., ge=0.0)
    consumption_roll3_std: float = Field(default=0.0, ge=0.0)
    stock_change_1m: float = 0.0
    stock_to_consumption_ratio: float = Field(..., ge=0.0)
    estimated_days_of_stock: float = Field(..., ge=0.0)
    historical_stockout_rate: float = Field(..., ge=0.0, le=1.0)
    facility_type_encoded: int = Field(default=0, ge=0)
    district_encoded: int = Field(default=0, ge=0)
    is_rainy_season: int = Field(default=0, ge=0, le=1)
    sin_month: float = Field(default=0.0, ge=-1.0, le=1.0)
    cos_month: float = Field(default=1.0, ge=-1.0, le=1.0)
    consumption_surge_ratio: float = Field(default=1.0, ge=0.0)
    stockout_acceleration: float = Field(default=0.0, ge=-1.0, le=1.0)


class PredictionResponse(BaseModel):
    model_type: str
    hf_pk: Any
    productID: Any
    medicine_name: str
    district: str
    facility_type: str
    current_stock: float
    current_consumption: float
    estimated_days_of_stock: float
    historical_stockout_rate: float
    stockout_probability: float
    predicted_stockout: int
    risk_level: str
    recommended_order_qty: int
    safety_stock: int


class BatchPredictionRequest(BaseModel):
    model_type: str = Field(default="calibrated", pattern="^(calibrated|gbm|baseline)$")
    items: List[PredictionRequest] = Field(..., min_length=1, max_length=500)


class ReorderRequest(BaseModel):
    current_stock: float = Field(..., ge=0.0)
    monthly_consumption: float = Field(..., ge=0.0)
    consumption_std: float = Field(default=0.0, ge=0.0)
    lead_time_days: int = Field(default=14, ge=1, le=120)
    review_period_days: int = Field(default=30, ge=1, le=180)
    service_level_z: float = Field(default=1.65, ge=0.5, le=3.5)


class RebalanceRequest(BaseModel):
    district: Optional[str] = None
    target_hf_pk: Optional[int] = None
    target_product_id: Optional[int] = None
    min_surplus_days: float = Field(default=45.0, ge=1.0)
    reserve_days_buffer: float = Field(default=30.0, ge=0.0)
    max_distance_km: Optional[float] = Field(default=None, gt=0.0)
    max_transfers: int = Field(default=25, ge=1, le=200)


class SimulationRequest(BaseModel):
    current_stock: float = Field(..., ge=0.0)
    monthly_consumption: float = Field(..., ge=0.0)
    consumption_std: float = Field(default=0.0, ge=0.0)
    horizon_days: int = Field(default=30, ge=1, le=180)
    lead_time_mean_days: float = Field(default=14.0, ge=1.0, le=120.0)
    lead_time_std_days: float = Field(default=4.0, ge=0.0, le=60.0)
    incoming_order_qty: float = Field(default=0.0, ge=0.0)
    demand_surge_multiplier: float = Field(default=1.0, ge=0.1, le=5.0)
    n_simulations: int = Field(default=1000, ge=100, le=5000)


class AlertGenerateRequest(BaseModel):
    district: Optional[str] = None
    min_severity: str = Field(default="WARNING", pattern="^(CRITICAL|WARNING|WATCH)$")
    max_alerts: int = Field(default=25, ge=1, le=200)
    dispatch_channel: Optional[str] = Field(default=None, pattern="^(dry_run|sms|email|webhook)$")
