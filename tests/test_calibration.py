from features.inference import FraudPredictor


def test_calibrator_is_loaded_and_returns_a_probability():
    predictor = FraudPredictor.from_default_paths()
    assert predictor.calibrator is not None

    result = predictor.predict({"location": "NY", "amount": 250})
    assert "calibrated_probability" in result
    assert 0.0 <= result["calibrated_probability"] <= 1.0
