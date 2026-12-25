from features.inference import FraudPredictor


def test_top_factors_have_the_expected_shape():
    predictor = FraudPredictor.from_default_paths()
    result = predictor.predict({"location": "NY", "amount": 250})

    factors = result["top_factors"]
    assert factors, "explainer returned nothing"
    for f in factors:
        assert set(f) == {"feature", "value", "contribution", "share", "direction"}
        assert f["direction"] in {"increases_risk", "decreases_risk"}
        assert 0.0 <= f["share"] <= 1.0


def test_factors_are_ordered_by_contribution():
    predictor = FraudPredictor.from_default_paths()
    result = predictor.predict({"location": "NY", "amount": 250}, top_k=5)

    shares = [abs(f["contribution"]) for f in result["top_factors"]]
    assert shares == sorted(shares, reverse=True)
