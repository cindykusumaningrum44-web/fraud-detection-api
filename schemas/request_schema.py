# schemas/request_schema.py
"""
Schema request untuk /predict.

Hanya `location` dan `amount` yang wajib. Field lain opsional; kalau tidak
dikirim, `features/feature_builder.py` akan memakai default yang aman
(sebelumnya semua fitur diisi 0, sekarang bisa diisi nyata dari UI).
"""

from typing import Optional, Union

from pydantic import BaseModel, Field, field_validator


class PredictRequest(BaseModel):
    # ---------- wajib ----------
    location: Union[int, str] = Field(..., description="ID lokasi atau nama state")
    amount: float = Field(..., description="Jumlah nominal transaksi")

    # ---------- transaksi (opsional) ----------
    transaction_type: Optional[str] = Field(None, description="purchase / refund")
    transaction_category: Optional[str] = Field(None, description="food_dining, grocery_pos, ...")
    hour_of_day: Optional[int] = Field(None, ge=0, le=23)
    day_of_week: Optional[int] = Field(None, ge=0, le=6)

    # ---------- customer (opsional) ----------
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

    # ---------- merchant (opsional) ----------
    merchant_id: Optional[float] = None
    merchant_name: Optional[str] = None
    merchant_lat: Optional[float] = None
    merchant_long: Optional[float] = None

    # ---------- agregat training (opsional) ----------
    fraud_rate_by_location: Optional[float] = Field(None, ge=0, le=1)
    mean_amount_by_location: Optional[float] = Field(None, ge=0)

    @field_validator("amount")
    @classmethod
    def amount_must_be_positive(cls, v):
        if v <= 0:
            raise ValueError("amount harus > 0")
        return v

    @field_validator("location")
    @classmethod
    def location_must_be_valid(cls, v):
        if isinstance(v, bool):
            raise ValueError("location tidak valid")
        if isinstance(v, int) and v < 0:
            raise ValueError("location harus >= 0")
        if isinstance(v, str) and not v.strip():
            raise ValueError("location tidak boleh kosong")
        return v
