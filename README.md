# Week 3 Assignment: DeliveryIQ

This repository completes the requirements listed in [`ASSIGNMENT.md`](ASSIGNMENT.md), an end-to-end tabular machine-learning application for estimating late-delivery risk.

## Chosen track

**Track A — Standard.** The project extends the provided DeliveryIQ starter using its fictional delivery-orders dataset. Track B was not chosen.

## Required deliverables

| # | Requirement in `ASSIGNMENT.md` | Completion and location |
|---|---|---|
| 1 | Problem framing and leakage check | The target is `is_late`; checkout-safe inputs and rejected post-checkout columns are described in [`08_deliveryiq_starter/MODEL_CARD.md`](08_deliveryiq_starter/MODEL_CARD.md). Feature selection and derived feature are implemented in [`08_deliveryiq_starter/pipeline.py`](08_deliveryiq_starter/pipeline.py). |
| 2 | Leakage-aware train/validation/test split | [`08_deliveryiq_starter/train.py`](08_deliveryiq_starter/train.py) creates stratified 60/20/20 splits with `random_state=42` before fitting preprocessing. Candidate comparisons use the same validation split; test data is evaluated after selecting the model. |
| 3 | Preprocessing pipeline | [`08_deliveryiq_starter/pipeline.py`](08_deliveryiq_starter/pipeline.py) combines imputation, one-hot encoding, scaling, and the estimator in a `ColumnTransformer` and `Pipeline`. |
| 4 | Baseline and at least two candidate models | [`08_deliveryiq_starter/train.py`](08_deliveryiq_starter/train.py) compares a `DummyClassifier`, Logistic Regression, two Decision Tree depths, and two Random Forest configurations on the same validation rows. |
| 5 | Metrics and error analysis | [`08_deliveryiq_starter/train.py`](08_deliveryiq_starter/train.py) compares validation precision, recall, and F1 and reports sealed-test TN, FP, FN, TP, precision, recall, and F1 at the same 0.35 cutoff used by the app. It prints concrete false-alarm and missed-case examples when present. [`08_deliveryiq_starter/MODEL_CARD.md`](08_deliveryiq_starter/MODEL_CARD.md) records the current results and interpretation. |
| 6 | Saved model and validated inference | Training saves the fitted pipeline as `artifacts/deliveryiq_v1.joblib`. [`08_deliveryiq_starter/predict.py`](08_deliveryiq_starter/predict.py) reloads it and validates each order before prediction; invalid batch rows are reported as rejected. Generated artifacts and `*.joblib` files are excluded in [`.gitignore`](.gitignore). |
| 7 | Streamlit application | [`08_deliveryiq_starter/app.py`](08_deliveryiq_starter/app.py) provides live single-order prediction, CSV batch scoring, rejected-row status, and scored-CSV download. |
| 8 | README and model-card documentation | This README maps assignment requirements to their implementation. [`08_deliveryiq_starter/README.md`](08_deliveryiq_starter/README.md) provides setup and run commands. [`08_deliveryiq_starter/MODEL_CARD.md`](08_deliveryiq_starter/MODEL_CARD.md) describes intended use, data, validation results, model/cutoff choice, limitations, and when not to use ML. |

## Run and verify

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cd 08_deliveryiq_starter
python train.py
python predict.py
python -m pytest -q tests
streamlit run app.py
```

The model artifact is generated locally by training and is intentionally not committed.

## Grading and optional stretch

The assignment rubric weights problem framing and data handling at 20%, pipeline and reproducibility at 20%, evaluation and error analysis at 20%, Streamlit integration at 15%, code and documentation at 10%, and responsible-use discussion at 15%.

The optional `GridSearchCV` or K-Means stretch is not part of this Track A implementation. The assignment brief specifies a 10% deduction per day after the due date.
