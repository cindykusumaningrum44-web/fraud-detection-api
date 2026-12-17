"""
Explainer sederhana untuk Fraud Detection API.

Tujuan: memberi tahu fitur mana yang paling mendorong / menahan skor fraud
untuk SATU transaksi, tanpa menambah dependency baru (tanpa SHAP).

Metode: "signed importance x standardized deviation" (aproksimasi orde-1).

    contrib_j = importance_j * z_j * sign(coef_logreg_j)

- z_j  = nilai fitur setelah ColumnTransformer (fitur numerik sudah di-StandardScaler,
         jadi z_j = berapa standar deviasi nilai ini dari rata-rata training).
- importance_j = rata-rata berbobot (sesuai weights VotingClassifier) dari
         feature_importances_ (RF, GB) dan |coef| (LogReg), dinormalisasi.
- sign diambil dari koefisien LogisticRegression (satu-satunya komponen ensemble
   yang punya arah eksplisit).

Ini BUKAN SHAP / causal attribution. Arah & besarannya aproksimasi linear,
cukup untuk menjelaskan "kenapa transaksi ini dicurigai" di dashboard.
"""

from typing import Dict, List

import numpy as np


METHOD_NOTE = (
    "Perkiraan orde-1: importance global x simpangan nilai dari rata-rata "
    "training, arah dari koefisien LogisticRegression. Bukan SHAP."
)


def _dense(x) -> np.ndarray:
    """Ubah output ColumnTransformer (bisa sparse) jadi ndarray 1D."""
    if hasattr(x, "toarray"):
        x = x.toarray()
    return np.asarray(x, dtype=float).ravel()


class RiskExplainer:
    def __init__(self, preprocessor, model):
        self.preprocessor = preprocessor
        self.model = model

        self.feature_names = list(preprocessor.get_feature_names_out())
        self.parent = self._build_parent_map()
        self.importance, self.coef_sign = self._build_importance()

    # ---------- mapping transformed index -> kolom asli ----------
    def _build_parent_map(self) -> List[str]:
        parent: List[str] = [None] * len(self.feature_names)
        blocks = {name: (trans, cols) for name, trans, cols in self.preprocessor.transformers_}

        for block_name, sl in self.preprocessor.output_indices_.items():
            if block_name not in blocks or sl.stop <= sl.start:
                continue
            _, cols = blocks[block_name]
            cols = list(cols)

            onehot = None
            trans = blocks[block_name][0]
            if hasattr(trans, "steps"):
                onehot = trans.steps[-1][1]
            elif hasattr(trans, "categories_"):
                onehot = trans

            if onehot is not None and hasattr(onehot, "categories_"):
                idx = sl.start
                for col, cats in zip(cols, onehot.categories_):
                    for _ in cats:
                        if idx < sl.stop:
                            parent[idx] = str(col)
                        idx += 1
            else:
                for offset, col in enumerate(cols):
                    if sl.start + offset < sl.stop:
                        parent[sl.start + offset] = str(col)

        # fallback: pakai nama hasil get_feature_names_out
        for i, name in enumerate(self.feature_names):
            if parent[i] is None:
                parent[i] = name.split("__", 1)[-1]
        return parent

    # ---------- importance global + arah ----------
    def _build_importance(self):
        n = len(self.feature_names)
        importance = np.zeros(n)
        coef_sign = np.ones(n)

        if hasattr(self.model, "estimators_"):
            estimators = list(self.model.estimators_)
            weights = list(getattr(self.model, "weights", [1.0] * len(estimators)))
        else:  # model tunggal
            estimators = [self.model]
            weights = [1.0]

        total_w = float(sum(weights)) or 1.0

        for est, w in zip(estimators, weights):
            w = w / total_w
            if hasattr(est, "feature_importances_"):
                fi = np.asarray(est.feature_importances_, dtype=float)
                s = fi.sum()
                if s > 0:
                    importance += w * (fi / s)
            elif hasattr(est, "coef_"):
                coef = np.ravel(est.coef_)
                if coef.size != n:
                    continue
                coef_sign = np.sign(coef)
                coef_sign[coef_sign == 0] = 1.0
                s = np.abs(coef).sum()
                if s > 0:
                    importance += w * (np.abs(coef) / s)

        s = importance.sum()
        if s > 0:
            importance = importance / s
        return importance, coef_sign

    # ---------- API utama ----------
    def explain(self, X_transformed, row: Dict, top_k: int = 5) -> Dict:
        z = _dense(X_transformed)
        contrib = self.importance * z * self.coef_sign

        # agregasi one-hot kembali ke kolom aslinya
        grouped: Dict[str, float] = {}
        best: Dict[str, float] = {}   # |kontribusi| terbesar per kolom
        for i, col in enumerate(self.parent):
            if contrib[i] == 0.0:
                continue
            grouped[col] = grouped.get(col, 0.0) + float(contrib[i])
            if z[i] != 0.0 and abs(contrib[i]) > best.get(col, 0.0):
                best[col] = abs(float(contrib[i]))

        total_abs = sum(abs(v) for v in grouped.values()) or 1.0
        ordered = sorted(grouped.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_k]

        factors = []
        for col, value in ordered:
            raw = row.get(col, None)
            try:
                raw = float(raw) if raw is not None and np.isfinite(float(raw)) else raw
            except (TypeError, ValueError):
                pass
            factors.append(
                {
                    "feature": col,
                    "value": raw,
                    "contribution": round(value, 6),
                    "share": round(abs(value) / total_abs, 4),
                    "direction": "increases_risk" if value > 0 else "decreases_risk",
                }
            )

        return {
            "method": "importance_x_deviation",
            "note": METHOD_NOTE,
            "top_factors": factors,
        }
