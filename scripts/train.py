"""Retrain the fraud model from fraudTrain.csv.

Only the training path lives here; the EDA stays in Fraud_Detection.ipynb. The
features are built with features.feature_builder.build_features, the exact same
function the API uses, so a retrained model can never see a different feature set
than the one it is scored with.

Usage:
    python scripts/train.py --rows 20000
    python scripts/train.py --rows 100000 --out models/candidate

Artifacts land in models/candidate/ on purpose: this script must not overwrite the
model that app.py loads. Promote by hand once the metrics look right.
"""

import argparse
import json
import os
import sys
import zipfile
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from features.feature_builder import FEATURE_COLUMNS, build_features

SEED = 42
TRAIN_CSV = "data/fraudTrain.csv"
ZIP_PATH = "data/kartik.zip"


def load_training_frame(rows: int) -> pd.DataFrame:
    """Read fraudTrain.csv, pulling it out of data/kartik.zip if needed."""
    if not os.path.exists(TRAIN_CSV):
        if not os.path.exists(ZIP_PATH):
            raise FileNotFoundError(
                f"{TRAIN_CSV} not found and {ZIP_PATH} is missing too. "
                "Get the dataset from kaggle.com/datasets/kartik2112/fraud-detection"
            )
        print("extracting fraudTrain.csv from kartik.zip ...")
        with zipfile.ZipFile(ZIP_PATH) as z:
            z.extract("fraudTrain.csv", "data")

    df = pd.read_csv(TRAIN_CSV)
    print(f"fraudTrain.csv: {len(df):,} rows, fraud {df['is_fraud'].mean():.4%}")
    if rows and rows < len(df):
        df = df.sample(n=rows, random_state=SEED).reset_index(drop=True)
        print(f"sampled {len(df):,} rows, fraud {df['is_fraud'].mean():.4%}")
    return df


def to_feature_rows(sample: pd.DataFrame):
    """Turn fraudTrain rows into the same dicts the API receives.

    The aggregates the notebook built by hand (cell 48-50) are rebuilt here from
    the same frame, otherwise those features arrive as NaN and the imputer drops
    them.
    """
    ts = pd.to_datetime(sample["trans_date_trans_time"], errors="coerce")
    mean_by_state = sample.groupby("state")["amt"].mean().to_dict()
    fraud_rate_by_state = sample.groupby("state")["is_fraud"].mean().to_dict()
    per_card = sample.groupby("cc_num")["amt"].agg(["count", "mean"])
    dob = pd.to_datetime(sample["dob"], errors="coerce")
    age = ((ts - dob).dt.days / 365.25).fillna(40).astype(int)

    for i, r in enumerate(sample.itertuples(index=False)):
        yield {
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
            "mean_amount_by_location": mean_by_state.get(r.state),
            "fraud_rate_by_location": fraud_rate_by_state.get(r.state),
            "customer_no_transactions": float(per_card.loc[r.cc_num, "count"]),
            "avg_amount_per_transaction": float(per_card.loc[r.cc_num, "mean"]),
        }


def build_preprocessor() -> ColumnTransformer:
    num_cols = [c for c in FEATURE_COLUMNS if c not in ("location", "customer_gender",
                                                        "customer_job", "customer_place_name",
                                                        "customer_zip_code", "merchant_name",
                                                        "transaction_type", "transaction_category")]
    cat_cols = [c for c in FEATURE_COLUMNS if c not in num_cols]

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="mean")),
                ("scaler", StandardScaler()),
            ]), num_cols),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]), cat_cols),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=20000,
                        help="how many training rows to use, 0 means all of them")
    parser.add_argument("--out", default="models/candidate")
    args = parser.parse_args()

    df = load_training_frame(args.rows)

    print("building features ...")
    X = pd.concat([build_features(d) for d in to_feature_rows(df)], ignore_index=True)
    y = df["is_fraud"].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )

    preprocessor = build_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)

    # same balancing the notebook used: undersample first, then oversample
    balancer = ImbPipeline([
        ("undersampler", RandomUnderSampler(random_state=SEED)),
        ("oversampler", SMOTE(random_state=SEED)),
    ])
    X_balanced, y_balanced = balancer.fit_resample(X_train_t, y_train)
    print(f"train rows {len(y_train):,} -> balanced {len(y_balanced):,}")

    model = VotingClassifier(
        estimators=[
            ("logistic_regression", LogisticRegression(solver="liblinear", random_state=SEED)),
            ("random_forest", RandomForestClassifier(random_state=SEED)),
            ("gradient_boosting", GradientBoostingClassifier(random_state=SEED)),
        ],
        voting="soft",
        weights=[0.3, 0.3, 0.4],
    )
    model.fit(X_balanced, y_balanced)

    p = model.predict_proba(X_test_t)[:, 1]
    metrics = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "script": "scripts/train.py",
        "rows_used": int(len(df)),
        "seed": SEED,
        "test_rows": int(len(y_test)),
        "test_fraud_rate": round(float(y_test.mean()), 6),
        "auc_roc": round(float(roc_auc_score(y_test, p)), 4),
        "pr_auc": round(float(average_precision_score(y_test, p)), 4),
    }
    print(json.dumps(metrics, indent=2))

    os.makedirs(args.out, exist_ok=True)
    joblib.dump(preprocessor, os.path.join(args.out, "preprocessor.joblib"))
    joblib.dump(model, os.path.join(args.out, "ensemble.joblib"))
    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nartifacts written to {args.out}/ (the live model in models/ is untouched)")


if __name__ == "__main__":
    main()
