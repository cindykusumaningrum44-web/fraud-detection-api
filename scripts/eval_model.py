"""Evaluate the model on fraudTest.csv, the split that was not used for training."""

import json
import os
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

# The repo root has to be importable when this runs as `python scripts/eval_model.py`,
# because Python would otherwise only put scripts/ on sys.path.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from features.feature_builder import build_features
from features.inference import DEFAULT_PREPROCESSOR_PATH

N_SAMPLE = 25000
SEED = 42

df = pd.read_csv("data/fraudTest.csv")
print(f"total baris test: {len(df):,} | fraud rate: {df['is_fraud'].mean():.4%}")

# random sample, stratified so there are enough fraud rows for recall to mean something
fraud = df[df.is_fraud == 1]
legit = df[df.is_fraud == 0].sample(frac=1 / max(1, len(df[df.is_fraud == 0]) / (N_SAMPLE - len(fraud))), random_state=SEED)
sample = pd.concat([fraud, legit]).sample(frac=1, random_state=SEED).reset_index(drop=True)
print(f"sampel: {len(sample):,} baris | fraud {int(sample.is_fraud.sum()):,} ({sample.is_fraud.mean():.2%})")

ts = pd.to_datetime(sample["trans_date_trans_time"], errors="coerce")
dob = pd.to_datetime(sample["dob"], errors="coerce")
age = ((ts - dob).dt.days / 365.25).fillna(40).astype(int)

rows = []
for i, r in enumerate(sample.itertuples(index=False)):
    rows.append(
        {
            "location": r.state,
            "amount": r.amt,
            "customer_lat": r.lat,
            "customer_long": r.long,
            "merchant_lat": r.merch_lat,
            "merchant_long": r.merch_long,
            "customer_city_population": r.city_pop,
            "age": int(age.iloc[i]),
            "customer_gender": r.gender,
            "customer_job": r.job,
            "customer_place_name": r.city,
            "customer_zip_code": str(r.zip),
            "merchant_name": r.merchant,
            "transaction_category": r.category,
            "hour_of_day": int(ts.iloc[i].hour) if pd.notna(ts.iloc[i]) else 12,
            "day_of_week": int(ts.iloc[i].weekday()) if pd.notna(ts.iloc[i]) else 0,
        }
    )

X = pd.concat([build_features(d) for d in rows], ignore_index=True)
pre = joblib.load(DEFAULT_PREPROCESSOR_PATH)
model = joblib.load("models/ensemble_model_enhanced.joblib")
p = model.predict_proba(pre.transform(X))[:, 1]
y = sample.is_fraud.to_numpy()
# weights so the effective prevalence matches the real data (0.386%) instead of
# the 8.58% the sample happens to contain
n_legit_all = int((df.is_fraud == 0).sum())
n_legit_smp = int((sample.is_fraud == 0).sum())
w = np.where(y == 1, 1.0, n_legit_all / max(1, n_legit_smp))
amt = sample.amt.to_numpy()
np.save("data/eval_p.npy", p)
np.save("data/eval_y.npy", y)
np.save("data/eval_amt.npy", amt)

calibrator = joblib.load("models/calibrator.joblib")
p_cal = np.clip(calibrator.predict(p), 0.0, 1.0)

# Cost is kept in the same currency as `amt`, which is USD. A manual review is
# assumed to cost about $1.56 (Rp 25,000 at 16,000). Change this one number if
# your real review cost differs, the ranking of the thresholds follows it.
REVIEW_COST_USD = 1.56

from sklearn.metrics import average_precision_score, roc_auc_score

metrics = {
    "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "script": "scripts/eval_model.py",
    "model": "models/ensemble_model_enhanced.joblib",
    "sample_rows": int(len(sample)),
    "sample_fraud_rows": int(sample.is_fraud.sum()),
    "seed": SEED,
    "auc_roc": round(roc_auc_score(y, p), 4),
    "pr_auc": round(average_precision_score(y, p), 4),
    "pr_auc_baseline": round(float(y.mean()), 4),
    "brier_raw": round(float(((p - y) ** 2).mean()), 6),
    "brier_calibrated": round(float(((p_cal - y) ** 2).mean()), 6),
    "assumptions": {
        "currency": "USD",
        "review_cost_usd": REVIEW_COST_USD,
    },
    "thresholds": [],
    "calibration": [],
}

print(f"\nAUC-ROC   : {roc_auc_score(y, p):.4f}")
print(f"PR-AUC    : {average_precision_score(y, p):.4f}  (baseline acak = {y.mean():.4f})")

print("\nthreshold | reviews | precision | recall | fraud lolos | cost (USD)")
for thr in [0.30, 0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]:
    flag = p >= thr
    tp = int((flag & (y == 1)).sum())
    fp = int((flag & (y == 0)).sum())
    fn = int((~flag & (y == 1)).sum())
    prec = (tp) / max(1e-9, tp + fp * (n_legit_all / max(1, n_legit_smp)))
    rec = tp / max(1, tp + fn)
    fp_eff = fp * (n_legit_all / max(1, n_legit_smp))
    reviews = int(tp + fp_eff)
    cost = int(fn * amt[y == 1].mean()) + int(fp_eff * REVIEW_COST_USD)
    print(f"   {thr:.2f}   | {reviews:>7,}  | {prec:8.3f}  | {rec:.3f}  | {fn:>5,}  | {cost:>14,}")
    metrics["thresholds"].append({
        "threshold": thr,
        "reviews": reviews,
        "precision": round(prec, 3),
        "recall": round(rec, 3),
        "missed_fraud": fn,
        "cost_usd": cost,
    })

print("\nkalibrasi (rata-rata prediksi vs aktual):")
for lo, hi in [(0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.01)]:
    m = (p >= lo) & (p < hi)
    if m.sum():
        print(f"  p {lo:.1f}-{hi:.1f}: n={int(m.sum()):>6,} | rata-rata prediksi {p[m].mean():.3f} | aktual {y[m].mean():.3f}")
        metrics["calibration"].append({
            "bucket": f"{lo:.1f}-{hi:.1f}",
            "rows": int(m.sum()),
            "predicted_mean": round(float(p[m].mean()), 3),
            "calibrated_mean": round(float(p_cal[m].mean()), 3),
            "actual": round(float(y[m].mean()), 3),
        })

out_path = "models/metrics.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)
print(f"\nmetrik ditulis ke {out_path}")
