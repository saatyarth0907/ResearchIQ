# Model artifacts

The existing local `inflation_ridge.joblib` is preserved and excluded from Git.
Only load trusted joblib files; they can execute Python code.

It is a fitted StandardScaler + OneHotEncoder + Ridge(alpha=1) pipeline,
serialized with scikit-learn 1.6.1. The API checks its feature contract and a
finite probe prediction. It must run with the pinned scikit-learn version.
Its original training split, provenance, and validation metrics were not saved,
so no accuracy or leakage claim can be made about that artifact.

Generate a new model on a clean clone with `python -m src.models.train`.
Existing artifacts require an explicit `--overwrite`, or use `--output` to keep
both. The new training command uses observed prior calendar years, splits all
countries at the same year boundary, fits preprocessing only on training rows,
and reports holdout MAE against persistence. The holdout is a sequence of
one-year forecasts with observed history, not a recursive multi-year forecast.
Metrics apply only to the newly generated artifact; they do not validate the
preserved model. Metrics and generated artifacts are ignored by Git.
