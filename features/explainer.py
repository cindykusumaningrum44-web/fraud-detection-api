"""
A small explainer for the fraud detection API.

It answers one question: which features pushed the fraud score up or held it
down for a single transaction. No new dependency, so no SHAP.

Method: signed importance times standardized deviation, a first order
approximation.

    contrib_j = importance_j * z_j * sign(coef_logreg_j)

- z_j is the feature value after the ColumnTransformer. Numeric features are
  already StandardScaler'd, so z_j is how many standard deviations this value
  sits from the training mean.
- importance_j is the weighted mean (using the VotingClassifier weights) of
  feature_importances_ from RF and GB and |coef| from LogReg, normalised.
- sign comes from the LogisticRegression coefficients, the only ensemble member
  with an explicit direction.

This is not SHAP and not causal attribution. Direction and size are a linear
approximation, good enough to say why a transaction looks suspicious on the
dashboard.
"""

from typing import Dict, List

import numpy as np


METHOD_NOTE = (
    "First order approximation: global importance times deviation from the "
    "training mean, direction from the LogisticRegression coefficients. "
    "Not SHAP."
)


def _dense(x) -> np.ndarray:
    """Turn ColumnTransformer output (possibly sparse) into a 1D ndarray."""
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

    # ---------- map transformed index back to the original column ----------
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

        # fallback: use the names from get_feature_names_out
        for i, name in enumerate(self.feature_names):
            if parent[i] is None:
                parent[i] = name.split("__", 1)[-1]
        return parent

    # ---------- global importance and direction ----------
    def _build_importance(self):
        n = len(self.feature_names)
        importance = np.zeros(n)
        coef_sign = np.ones(n)

        if hasattr(self.model, "estimators_"):
            estimators = list(self.model.estimators_)
            weights = list(getattr(self.model, "weights", [1.0] * len(estimators)))
        else:  # single model, not an ensemble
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

    # ---------- public API ----------
    def explain(self, X_transformed, row: Dict, top_k: int = 5) -> Dict:
        z = _dense(X_transformed)
        contrib = self.importance * z * self.coef_sign

        # fold the one-hot columns back into their original column
        grouped: Dict[str, float] = {}
        best: Dict[str, float] = {}   # largest |contribution| per column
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
