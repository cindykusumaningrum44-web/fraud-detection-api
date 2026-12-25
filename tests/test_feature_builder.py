import math

from features.feature_builder import FEATURE_COLUMNS, build_features


def test_returns_all_columns_in_training_order():
    df = build_features({"location": "NY", "amount": 250})
    assert list(df.columns) == FEATURE_COLUMNS
    assert len(FEATURE_COLUMNS) == 29


def test_state_abbreviation_is_expanded():
    df = build_features({"location": "NY", "amount": 250})
    assert df["location"].iloc[0] == "New York"


def test_missing_fields_stay_nan():
    df = build_features({"location": "NY", "amount": 250})
    assert math.isnan(df["merchant_id"].iloc[0])
