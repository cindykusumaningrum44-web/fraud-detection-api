import math
import os
from datetime import datetime
from typing import Any, Dict

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREPROCESSOR_PATH = os.path.join(BASE_DIR, "models", "preprocessor_enhanced.joblib")

# COLUMN ORDER FROM TRAINING, THE ORDER IS NOT OPTIONAL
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
    """Read a number from any input shape; None / '' / NaN falls back to default."""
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


# Full state name <-> abbreviation. The model was trained on FULL NAMES
# (notebook: df['location'] = df['state'].map(us_reverse)). Sending a raw "NY"
# means OneHotEncoder has never seen it (handle_unknown='ignore'), every
# categorical feature is zero and the prediction comes out the same for any
# input. So map it here.
_ABBREV_TO_STATE = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas",
    "CA": "California", "CO": "Colorado", "CT": "Connecticut",
    "DE": "Delaware", "DC": "District of Columbia", "FL": "Florida",
    "GA": "Georgia", "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois",
    "IN": "Indiana", "IA": "Iowa", "KS": "Kansas", "KY": "Kentucky",
    "LA": "Louisiana", "ME": "Maine", "MD": "Maryland",
    "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota",
    "MS": "Mississippi", "MO": "Missouri", "MT": "Montana",
    "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire",
    "NJ": "New Jersey", "NM": "New Mexico", "NY": "New York",
    "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio",
    "OK": "Oklahoma", "OR": "Oregon", "PA": "Pennsylvania",
    "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota",
    "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VT": "Vermont",
    "VA": "Virginia", "WA": "Washington", "WV": "West Virginia",
    "WI": "Wisconsin", "WY": "Wyoming", "AS": "American Samoa",
    "GU": "Guam", "MP": "Northern Mariana Islands", "PR": "Puerto Rico",
    "UM": "United States Minor Outlying Islands", "VI": "Virgin Islands, U.S.",
}


def _cat(value: Any) -> str:
    """Category to string, empty becomes 'nan'.

    Training ran `astype(str)` on the categorical columns, so NaN there became
    the string 'nan' and 'nan' is a real OneHotEncoder category. Sending
    np.nan from here would mismatch every categorical feature and zero them
    all out.
    """
    if value is None:
        return "nan"
    if isinstance(value, float) and math.isnan(value):
        return "nan"
    text = str(value).strip()
    return text if text else "nan"


def _num_opt(value: Any) -> float:
    """A number, or NaN when the field was not sent (which means unknown)."""
    if value is None:
        return float("nan")
    if isinstance(value, str) and not value.strip():
        return float("nan")
    return _num(value, float("nan"))


def _ratio_opt(num: float, den: float) -> float:
    """A ratio, NaN when either side is unknown."""
    if pd.isna(num) or pd.isna(den):
        return float("nan")
    return float(num) / float(den) if den else 0.0


def _location(value: Any) -> str:
    """Normalise location to the training format: the full state name."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return "nan"  # numeric ids have no counterpart in the training data
    text = _cat(value)
    if text == "nan":
        return "nan"
    abbrev = text.upper()
    if abbrev in _ABBREV_TO_STATE:
        return _ABBREV_TO_STATE[abbrev]
    for name in _ABBREV_TO_STATE.values():
        if name.lower() == text.lower():
            return name
    return text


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
    Build one row with the 29 features in training order.

    Features that were sent are used as they are. Derived ones (distance, the
    ratios, amount_per_city_pop, the deviation) are computed here. Anything
    missing gets a safe default: 0, np.nan, or the current time.
    """

    now = datetime.now()

    amount = _num_opt(input_data.get("amount"))

    customer_lat = _num_opt(input_data.get("customer_lat"))
    customer_long = _num_opt(input_data.get("customer_long"))
    merchant_lat = _num_opt(input_data.get("merchant_lat"))
    merchant_long = _num_opt(input_data.get("merchant_long"))

    city_pop = _num_opt(input_data.get("customer_city_population"))
    no_trx = _num_opt(input_data.get("customer_no_transactions"))
    no_orders = _num_opt(input_data.get("customer_no_orders"))
    no_payments = _num_opt(input_data.get("customer_no_payments"))

    mean_amount_loc = _num_opt(input_data.get("mean_amount_by_location"))

    # only compute the distance when the coordinates are actually there
    has_coords = not any(
        pd.isna(v) for v in (customer_lat, customer_long, merchant_lat, merchant_long)
    )
    distance = (
        haversine_km(customer_lat, customer_long, merchant_lat, merchant_long)
        if has_coords
        else float("nan")
    )

    hour = input_data.get("hour_of_day")
    hour = int(_num(hour, now.hour))
    dow = input_data.get("day_of_week")
    dow = int(_num(dow, now.weekday()))

    feature_dict = {
        "location": _location(input_data.get("location")),
        "amount": amount,

        # customer
        "customer_lat": customer_lat,
        "customer_long": customer_long,
        "customer_city_population": city_pop,
        "customer_no_transactions": no_trx,
        "customer_no_orders": no_orders,
        "customer_no_payments": no_payments,
        "payments_per_order_ratio": _ratio_opt(no_payments, no_orders),
        "transactions_per_customer_ratio": _ratio_opt(no_trx, no_orders),
        "age": _num_opt(input_data.get("age")),
        "customer_gender": _cat(input_data.get("customer_gender")),
        "customer_job": _cat(input_data.get("customer_job")),
        "customer_place_name": _cat(input_data.get("customer_place_name")),
        "customer_zip_code": _cat(input_data.get("customer_zip_code")),

        # merchant
        "merchant_id": _num_opt(input_data.get("merchant_id")),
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
        "fraud_rate_by_location": _num_opt(input_data.get("fraud_rate_by_location")),
        "mean_amount_by_location": mean_amount_loc,
        "avg_amount_per_transaction": _ratio_opt(amount, no_trx),
        "amount_per_city_pop": _ratio_opt(amount, city_pop),
        "amount_deviation_from_location_mean": (
            amount - mean_amount_loc
            if not (pd.isna(amount) or pd.isna(mean_amount_loc))
            else float("nan")
        ),
    }

    df = pd.DataFrame([feature_dict])

    # the column order must match training
    df = df[FEATURE_COLUMNS]

    # NaN here is deliberate. The num_pipeline in the preprocessor carries a
    # SimpleImputer(strategy='mean') fitted during training, so NaN ends up as
    # the training mean (z = 0, neutral). Filling in a raw 0 instead would turn
    # avg_amount_per_transaction into z = -67 and drown out every other signal.
    return df
