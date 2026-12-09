"""Training and evaluation for registry models (plan section 2.3).

Importing this package pulls in nothing heavy: the estimator factories import
xgboost inside the functions, so `app.ml.training.common` stays usable for metric
helpers in a test run that never trains.
"""
