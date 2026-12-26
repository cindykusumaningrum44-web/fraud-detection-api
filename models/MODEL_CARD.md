# Model Card — Fraud Detection Ensemble

## What it is

A `VotingClassifier` that scores card transactions. Three models vote, with fixed
weights:

| Member | Weight |
|---|---|
| LogisticRegression | 0.3 |
| RandomForestClassifier | 0.3 |
| GradientBoostingClassifier | 0.4 |

The output is one number between 0 and 1. `features/inference.py` turns it into a
decision using two thresholds (see below). Nothing in this model is time aware:
it is a static artifact, retrained by hand.

## Training data

Three public Kaggle datasets, combined:

- `bhadramohit/credit-card-fraud-detection` — `credit_card_fraud_dataset.csv`
- `aryanrastogi7767/ecommerce-fraud-data` — `Customer_DF.csv`, `cust_transaction_details.csv`
- `kartik2112/fraud-detection` — `fraudTrain.csv` (training) and `fraudTest.csv` (evaluation)

Loading, cleaning, address parsing and the class balancing all happen in
`Fraud_Detection.ipynb` (98 cells). The classes were balanced with RUS + SMOTE,
which is the reason the raw probabilities are not trustworthy on their own (see
Calibration).

Evaluation split: `fraudTest.csv`, 555,719 transactions, **2,145 fraud (0.386%)**, not
used for training. The metrics below come from a stratified 25,000 row sample of
that split, weighted back to the real 0.386% prevalence.

## Files

| File | Size | Role |
|---|---|---|
| `ensemble_model_enhanced.joblib` | 19 MB | the model, this is the one loaded |
| `preprocessor_enhanced.joblib` | 49 KB | ColumnTransformer (imputer, scaler, one-hot) |
| `calibrator.joblib` | 1.4 KB | isotonic regression on top of the raw score |
| `metrics.json` | — | numbers below, produced by `scripts/eval_model.py` |
| `ensemble_model.joblib`, `preprocessor.joblib` | 13 MB / 4 KB | older versions kept as fallback, not loaded |

Pinned versions matter: scikit-learn 1.6.1, numpy 2.2.6, scipy 1.15.3, joblib 1.5.3.
A different scikit-learn raises `InconsistentVersionWarning` and can fail to
unpickle. The files were committed in `c2e8f4b` (2026-12-18); the training date of
the model itself is not recorded anywhere, that is a gap.

## Metrics

From `models/metrics.json` (generated 2026-12-26):

| Metric | Value | Note |
|---|---|---|
| AUC-ROC | 0.9963 | ranking ability |
| PR-AUC | 0.9753 | random baseline 0.0858 |
| Brier score, raw | 0.214053 | |
| Brier score, calibrated | 0.009947 | 21× better |

### Calibration

Why it was needed: with the classes balanced 50/50 during training, a raw score of
0.47 was returned for 13,073 transactions of which 0.1% were fraud. The isotonic
calibrator maps the raw score onto something that can be read as a probability.

| Raw score | Rows | Raw prediction | Calibrated | Actual |
|---|---|---|---|---|
| 0.0–0.2 | 29 | 0.180 | 0.000 | 0.000 |
| 0.2–0.4 | 6,642 | 0.360 | 0.000 | 0.000 |
| 0.4–0.6 | 13,073 | 0.472 | 0.001 | 0.001 |
| 0.6–0.8 | 2,745 | 0.666 | 0.029 | 0.028 |
| 0.8–1.0 | 2,511 | 0.949 | 0.823 | 0.820 |

Caveat: the calibrator was fitted on one half of the test split. This table is
measured on the whole sample, so it overlaps the fitting half and the numbers are
slightly optimistic. The report notes the held-out half gave 0.404 against 0.412.

## Thresholds and business cost

Cost assumptions: a manual review costs USD 1.56, the amount field in the data is
already USD. Figures below are per 555,719 transactions, weighted to the real
0.386% prevalence.

| Threshold | Reviews | Precision | Recall | Fraud missed | Total cost |
|---|---|---|---|---|---|
| 0.60 | 77,682 | 2.8% | 99.6% | 8 | $122,077 |
| 0.70 | 27,618 | 7.7% | 98.6% | 31 | $56,166 |
| **0.75** | 19,729 | 10.6% | 97.8% | 48 | **$52,868** |
| 0.85 (current) | 7,464 | 27.0% | 93.9% | 130 | $77,187 |
| 0.90 | 4,409 | 43.4% | 89.3% | 230 | $125,412 |

With no model at all, every fraud passes: about $1.13 M on the same population.

0.75 is the cheapest point but it triples the analyst workload (19,729 reviews
against 7,464) and drops precision to roughly 1 in 9. 0.85 is the current default
because a review costs staff time as well as money. The crossover is at a review
cost of about **$3.56**: above that 0.85 wins, below it 0.75 does.

Both thresholds are env vars, `FRAUD_REVIEW_THRESHOLD` and `FRAUD_BLOCK_THRESHOLD`,
so this can be tuned without touching the code.

## How the decision is made

```
fraud_probability >= 0.85  -> BLOCK
fraud_probability >= 0.60  -> REVIEW
otherwise                  -> ALLOW
```

The thresholds are applied to the **raw** score, not the calibrated one. The
calibrated number is returned in the response as `calibrated_probability` and shown
in the UI, but it does not influence the decision. That is a deliberate choice
matching the cost table above; if the thresholds are ever re-picked on calibrated
probabilities, the numbers must be recalculated first.

## Limitations

- Static artifact. Drift since the training data was collected is not measured.
- Evaluation is on a 25,000 row sample, weighted back to real prevalence, not on
  the full 555,719 rows.
- Calibrated probabilities are partly in-sample (see above).
- Explanations (`top_factors`) are a first order approximation, importance times
  deviation; they are not SHAP and not causal.
- `fraud_rate_by_location` and `mean_amount_by_location` are assumed features. If
  the caller sends 0, derived features such as `amount_deviation_from_location_mean`
  are computed from 0 and the score is not meaningful.
- No fairness analysis by gender, age or location has been done.
- The model was trained on public datasets, not on real transaction data from a
  business. It is a portfolio artifact, not something to put in front of real
  customers without retraining.

## Reproduce the numbers

```bash
python scripts/eval_model.py     # writes models/metrics.json and prints the tables
```

Requires `data/fraudTest.csv` (not in the repo, 150 MB, from the Kaggle dataset
`kartik2112/fraud-detection`). The HTML version of this evaluation lives in
`artifacts/reports/model-evaluation.html`.
