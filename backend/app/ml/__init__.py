"""
ML Module — Disease-Specific Classifiers
==========================================
Exports:
  - dengue_classifier   : DengueNet ensemble (XGBoost + RF + GB)
  - malaria_classifier  : MalariaNet dual-stage ensemble (LogReg + ExtraTrees + XGBoost for detection; XGBoost + RF + GB for severity)
  - disease_ml_service  : Orchestration service (use this in pipeline)
"""

from app.ml.dengue_model import dengue_classifier
from app.ml.malaria_model import malaria_classifier
from app.ml.disease_ml_service import disease_ml_service

__all__ = ["dengue_classifier", "malaria_classifier", "disease_ml_service"]
