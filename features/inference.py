"""
Satu sumber logika prediksi untuk Flask (`app.py`) dan Streamlit (mode direct).

Dipakai dua-duanya supaya threshold & bentuk response tidak pernah beda:

    FraudPredictor.from_default_paths().predict({"location": ..., "amount": ...})
"""

import os
import time
from typing import Any, Dict, Optional

import joblib

from features.explainer import RiskExplainer
from features.feature_builder import build_features

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, "models", "ensemble_model_enhanced.joblib")
DEFAULT_PREPROCESSOR_PATH = os.path.join(BASE_DIR, "models", "preprocessor_enhanced.joblib")

def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


# Threshold bisa diatur tanpa ubah kode, mis. FRAUD_BLOCK_THRESHOLD=0.75.
# Dasar pemilihannya lihat reports/evaluasi-model.md (kurva biaya pada data uji).
THRESHOLD = _env_float("FRAUD_REVIEW_THRESHOLD", 0.6)   # >= ini masuk REVIEW
HIGH_RISK = _env_float("FRAUD_BLOCK_THRESHOLD", 0.85)   # >= ini langsung BLOCK


def decide(fraud_prob: float) -> str:
    if fraud_prob >= HIGH_RISK:
        return "BLOCK"
    if fraud_prob >= THRESHOLD:
        return "REVIEW"
    return "ALLOW"


class FraudPredictor:
    def __init__(self, model_path: str = None, preprocessor_path: str = None):
        model_path = model_path or DEFAULT_MODEL_PATH
        preprocessor_path = preprocessor_path or DEFAULT_PREPROCESSOR_PATH

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model tidak ditemukan: {model_path}")
        if not os.path.exists(preprocessor_path):
            raise FileNotFoundError(f"Preprocessor tidak ditemukan: {preprocessor_path}")

        self.model = joblib.load(model_path)
        self.preprocessor = joblib.load(preprocessor_path)

        # Kalibrator opsional (isotonic, dilatih di data uji). Tanpa ini angka
        # probabilitas terlalu tinggi karena training memakai RUS+SMOTE
        # (kelas diseimbangkan 50/50), padahal prevalensi fraud asli 0,39%.
        self.calibrator = None
        calib_path = os.path.join(
            os.path.dirname(model_path), "calibrator.joblib"
        )
        if os.path.exists(calib_path):
            try:
                self.calibrator = joblib.load(calib_path)
            except Exception:
                self.calibrator = None

        try:
            self.explainer: Optional[RiskExplainer] = RiskExplainer(
                self.preprocessor, self.model
            )
        except Exception:  # penjelasan opsional, jangan bunuh server
            self.explainer = None

    @classmethod
    def from_default_paths(cls) -> "FraudPredictor":
        return cls()

    @property
    def threshold(self) -> float:
        return THRESHOLD

    def predict(self, data: Dict[str, Any], top_k: int = 5) -> Dict[str, Any]:
        start = time.time()

        X_df = build_features(data)
        X = self.preprocessor.transform(X_df)
        fraud_prob = float(self.model.predict_proba(X)[0][1])

        decision = decide(fraud_prob)
        latency_ms = round((time.time() - start) * 1000, 2)

        # Peluang fraud terkalibrasi (bisa dibaca sebagai peluang nyata).
        calibrated = None
        if self.calibrator is not None:
            try:
                calibrated = float(self.calibrator.predict([fraud_prob])[0])
            except Exception:
                calibrated = None

        result: Dict[str, Any] = {
            # skor risiko mentah model (0-1) -> dipakai untuk keputusan
            "fraud_probability": round(fraud_prob, 4),
            "is_fraud": fraud_prob >= THRESHOLD,
            "decision": decision,
            "threshold": THRESHOLD,
            "latency_ms": latency_ms,
        }
        if calibrated is not None:
            result["calibrated_probability"] = round(calibrated, 6)

        if self.explainer is not None:
            try:
                exp = self.explainer.explain(
                    X, X_df.iloc[0].to_dict(), top_k=top_k
                )
                result["top_factors"] = exp["top_factors"]
                result["explanation_method"] = exp["method"]
                result["explanation_note"] = exp["note"]
            except Exception:
                pass

        return result
