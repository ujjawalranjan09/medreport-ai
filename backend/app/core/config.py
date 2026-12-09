import os
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

# Load root .env or backend .env
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", "..", "..", ".env"))
load_dotenv()

class Settings(BaseSettings):
    PROJECT_NAME: str = "MedReport AI"
    PROJECT_ID: str = "2026-27-AIML-25"
    VERSION: str = "1.0.0"
    API_V1_STR: str = "/api/v1"
    
    # Gemini API Settings
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    
    # Database
    DATABASE_URL: str = os.getenv("DATABASE_URL", "postgresql://postgres@localhost:5432/medreport_db")
    
    # Security
    JWT_SECRET: str = os.getenv("JWT_SECRET", "insecure-dev-only-jwt-secret-replace-me")
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 24  # 1 day
    
    # AES-256 Storage Encryption Key (32 bytes hex)
    AES_STORAGE_KEY: str = os.getenv("AES_STORAGE_KEY", "0" * 64)
    UPLOAD_DIR: str = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "storage", "encrypted_reports"))
    
    # OCR Settings
    TESSERACT_CMD: str = os.getenv("TESSERACT_CMD", r"C:\Program Files\Tesseract-OCR\tesseract.exe")
    TESSDATA_DIR: str = os.getenv("TESSDATA_DIR", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "tessdata")))
    
    # Redis / Celery
    REDIS_URL: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")

    # ML layer
    # Comma-separated registry keys. A key here is the only thing that makes a model
    # run on a report; removing it costs nothing else, and a registered but unlisted
    # head reports status "disabled" instead of falling back to a rule. The lab-panel
    # heads need their artifact under ML_ARTIFACT_DIR; without it they self-report
    # "disabled" with the retrain command, so this default is safe on a fresh clone.
    ML_ENABLED_MODELS: str = os.getenv(
        "ML_ENABLED_MODELS",
        "dengue,malaria,anemia,diabetes,ckd_stage,ckd_kfre,ascvd,nafld,dyslipidemia,thyroid_nhanes",
    )
    # Must resolve to the same directory as training/common.py's ARTIFACT_DIR
    # (backend/app/ml/artifacts); a second, non-existent root makes every model card report
    # card_available=false while the heads still load from the real one.
    ML_ARTIFACT_DIR: str = os.getenv(
        "ML_ARTIFACT_DIR", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "ml", "artifacts"))
    )
    ML_CACHE_DIR: str = os.getenv("ML_CACHE_DIR", "")
    # Loading a model can mean reading a joblib artifact or, for dengue, training.
    # Off by default: inference then happens on first request instead of at import.
    ML_PRELOAD: bool = os.getenv("ML_PRELOAD", "false").lower() == "true"
    ML_EAGER_TRAIN: bool = os.getenv("ML_EAGER_TRAIN", "false").lower() == "true"
    ML_SHAP_ENABLED: bool = os.getenv("ML_SHAP_ENABLED", "true").lower() == "true"
    ML_SEED: int = int(os.getenv("ML_SEED", "20240115"))

    class Config:
        case_sensitive = True

settings = Settings()
