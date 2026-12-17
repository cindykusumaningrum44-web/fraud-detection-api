import math
from datetime import datetime
from typing import Any, Dict

import numpy as np
import pandas as pd

# DAFTAR KOLOM SESUAI TRAINING (URUTAN WAJIB)
FEATURE_COLUMNS = [
    "location",
    "amount",
    "customer_lat",
    "customer_long",
    "merchant_lat",
    "merchant_long",
    "distance_customer_merchant",
    "customer_city_population",
    "customer_no_transactions",
    "customer_no_orders",
    "customer_no_payments",
    "payments_per_order_ratio",
    "transactions_per_customer_ratio",
    "age",
    "customer_gender",
    "customer_job",
    "customer_place_name",
    "customer_zip_code",
    "merchant_id",
    "merchant_name",
    "transaction_type",
    "transaction_category",
    "hour_of_day",
    "day_of_week",
    "fraud_rate_by_location",
    "mean_amount_by_location",
    "avg_amount_per_transaction",
    "amount_per_city_pop",
    "amount_deviation_from_location_mean",
]


def _num(value: Any, default: float = 0.0) -> float:
    """Ambil angka dari input apa pun; None/''/NaN -> default."""
    if value is None:
        return default
    if isinstance(value, str):
        if not value.strip():
            return default
        value = value.strip()
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(value) or math.isinf(value):
        return default
    return value


def _cat(value: Any):
    """Kategori: kosong -> np.nan supaya ditangani imputer/OneHotEncoder."""
    if value is None:
        return np.nan
    if isinstance(value, str):
        value = value.strip()
        return np.nan if value == "" else value
    return value


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _ratio(num: float, den: float) -> float:
    return float(num) / float(den) if den else 0.0


def build_features(input_data: Dict[str, Any]) -> pd.DataFrame:
    """
    Bentuk 1 baris DataFrame dengan 29 fitur sesuai urutan training.

    Fitur yang dikirim dipakai apa adanya; fitur turunan (distance, rasio,
    amount_per_city_pop, deviasi) dihitung di sini. Yang tidak dikirim
    diisi default aman (0 / np.nan / waktu sekarang).
    """

    now = datetime.now()

    amount = _num(input_data.get("amount"), 0.0)

    customer_lat = _num(input_data.get("customer_lat"))
    customer_long = _num(input_data.get("customer_long"))
    merchant_lat = _num(input_data.get("merchant_lat"))
    merchant_long = _num(input_data.get("merchant_long"))

    city_pop = _num(input_data.get("customer_city_population"))
    no_trx = _num(input_data.get("customer_no_transactions"))
    no_orders = _num(input_data.get("customer_no_orders"))
    no_payments = _num(input_data.get("customer_no_payments"))

    mean_amount_loc = _num(input_data.get("mean_amount_by_location"))

    # jarak hanya dihitung kalau koordinat benar-benar diisi
    has_coords = all(
        v != 0.0 for v in (customer_lat, customer_long, merchant_lat, merchant_long)
    )
    distance = (
        haversine_km(customer_lat, customer_long, merchant_lat, merchant_long)
        if has_coords
        else 0.0
    )

    hour = input_data.get("hour_of_day")
    hour = int(_num(hour, now.hour))
    dow = input_data.get("day_of_week")
    dow = int(_num(dow, now.weekday()))

    feature_dict = {
        "location": input_data.get("location", 0),
        "amount": amount,

        # customer
        "customer_lat": customer_lat,
        "customer_long": customer_long,
        "customer_city_population": city_pop,
        "customer_no_transactions": no_trx,
        "customer_no_orders": no_orders,
        "customer_no_payments": no_payments,
        "payments_per_order_ratio": _ratio(no_payments, no_orders),
        "transactions_per_customer_ratio": _ratio(no_trx, no_orders),
        "age": int(_num(input_data.get("age"))),
        "customer_gender": _cat(input_data.get("customer_gender")),
        "customer_job": _cat(input_data.get("customer_job")),
        "customer_place_name": _cat(input_data.get("customer_place_name")),
        "customer_zip_code": _cat(input_data.get("customer_zip_code")),

        # merchant
        "merchant_id": _num(input_data.get("merchant_id")),
        "merchant_name": _cat(input_data.get("merchant_name")),
        "merchant_lat": merchant_lat,
        "merchant_long": merchant_long,

        # transaction
        "transaction_type": _cat(input_data.get("transaction_type")),
        "transaction_category": _cat(input_data.get("transaction_category")),

        # time
        "hour_of_day": hour,
        "day_of_week": dow,

        # engineered / aggregate
        "distance_customer_merchant": distance,
        "fraud_rate_by_location": _num(input_data.get("fraud_rate_by_location")),
        "mean_amount_by_location": mean_amount_loc,
        "avg_amount_per_transaction": _ratio(amount, no_trx),
        "amount_per_city_pop": _ratio(amount, city_pop),
        "amount_deviation_from_location_mean": (amount - mean_amount_loc)
        if mean_amount_loc
        else 0.0,
    }

    df = pd.DataFrame([feature_dict])

    # PASTIKAN URUTAN KOLOM SESUAI TRAINING
    return df[FEATURE_COLUMNS]
