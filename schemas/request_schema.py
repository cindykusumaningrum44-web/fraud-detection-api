# schemas/request_schema.py
"""
Request schema for /predict.

Only `location` and `amount` are required. Everything else is optional; fields
you leave out get a safe default from `features/feature_builder.py` (the old
behaviour was to fill every feature with 0, now the UI can send real values).
"""

from typing import Optional, Union

from pydantic import BaseModel, Field, field_validator


class PredictRequest(BaseModel):
    # ---------- required ----------
    location: Union[int, str] = Field(..., description="location id or state name")
    amount: float = Field(..., description="transaction amount")

    # ---------- transaction (optional) ----------
    transaction_type: Optional[str] = Field(None, description="purchase / refund")
    transaction_category: Optional[str] = Field(None, description="food_dining, grocery_pos, ...")
    hour_of_day: Optional[int] = Field(None, ge=0, le=23)
    day_of_week: Optional[int] = Field(None, ge=0, le=6)

    # ---------- customer (optional) ----------
    customer_lat: Optional[float] = None
    customer_long: Optional[float] = None
    customer_city_population: Optional[float] = Field(None, ge=0)
    customer_no_transactions: Optional[float] = Field(None, ge=0)
    customer_no_orders: Optional[float] = Field(None, ge=0)
    customer_no_payments: Optional[float] = Field(None, ge=0)
    age: Optional[int] = Field(None, ge=0, le=120)
    customer_gender: Optional[str] = None
    customer_job: Optional[str] = None
    customer_place_name: Optional[str] = None
    customer_zip_code: Optional[str] = None

    # ---------- merchant (optional) ----------
    merchant_id: Optional[float] = None
    merchant_name: Optional[str] = None
    merchant_lat: Optional[float] = None
    merchant_long: Optional[float] = None

    # ---------- aggregates from the training data (optional) ----------
    fraud_rate_by_location: Optional[float] = Field(None, ge=0, le=1)
    mean_amount_by_location: Optional[float] = Field(None, ge=0)

    @field_validator("amount")
    @classmethod
    def amount_must_be_positive(cls, v):
        if v <= 0:
            raise ValueError("amount must be > 0")
        return v

    @field_validator("location")
    @classmethod
    def location_must_be_valid(cls, v):
        if isinstance(v, bool):
            raise ValueError("location is not valid")
        if isinstance(v, int) and v < 0:
            raise ValueError("location must be >= 0")
        if isinstance(v, str) and not v.strip():
            raise ValueError("location must not be empty")
        return v
