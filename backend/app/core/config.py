import os
from pydantic import ConfigDict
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

    # External LLM privacy boundary. "disabled" is the safe default; the only
    # other supported value is "redacted_text" (no raw files in either mode).
    EXTERNAL_LLM_MODE: str = os.getenv("EXTERNAL_LLM_MODE", "disabled")

    # PHI vault envelope encryption. Provider: "local" or "aws_kms".
    PHI_VAULT_PROVIDER: str = os.getenv("PHI_VAULT_PROVIDER", "local")
    PHI_VAULT_ACTIVE_KEY_ID: str = os.getenv("PHI_VAULT_ACTIVE_KEY_ID", "")
    # JSON object: {"v1": "<64 hex chars>", "v2": "<64 hex chars>"}
    PHI_VAULT_LOCAL_KEYS: str = os.getenv("PHI_VAULT_LOCAL_KEYS", "")
    PHI_VAULT_KMS_KEY_ID: str = os.getenv("PHI_VAULT_KMS_KEY_ID", "")
    PHI_VAULT_KMS_REGION: str = os.getenv("PHI_VAULT_KMS_REGION", "")
    PHI_VAULT_KMS_ENDPOINT_URL: str = os.getenv("PHI_VAULT_KMS_ENDPOINT_URL", "")
    UPLOAD_DIR: str = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "storage", "encrypted_reports"))
    
    # OCR Settings
    TESSERACT_CMD: str = os.getenv("TESSERACT_CMD", r"C:\Program Files\Tesseract-OCR\tesseract.exe")
    TESSDATA_DIR: str = os.getenv("TESSDATA_DIR", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "tessdata")))

    # ABDM (Ayushman Bharat Digital Mission) gateway: mock (offline simulator,
    # default) | sandbox (live NHA sandbox, needs ABDM_CLIENT_ID/SECRET + HIP id).
    ABDM_MODE: str = os.getenv("ABDM_MODE", "mock")
    ABDM_CLIENT_ID: str = os.getenv("ABDM_CLIENT_ID", "")
    ABDM_CLIENT_SECRET: str = os.getenv("ABDM_CLIENT_SECRET", "")
    ABDM_HIP_ID: str = os.getenv("ABDM_HIP_ID", "")
    ABDM_GATEWAY_BASE_URL: str = os.getenv("ABDM_GATEWAY_BASE_URL", "https://api.abdm.gov.in")
    
    # Redis / Celery (async reliability plane)
    REDIS_URL: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    CELERY_BROKER_URL: str = os.getenv("CELERY_BROKER_URL", "")  # defaults to REDIS_URL
    CELERY_RESULT_BACKEND: str = os.getenv("CELERY_RESULT_BACKEND", "")
    TASK_QUEUE_MODE: str = os.getenv("TASK_QUEUE_MODE", "inline")  # inline | celery
    JOB_MAX_RETRIES: int = int(os.getenv("JOB_MAX_RETRIES", "3"))
    JOB_RETRY_BACKOFF_BASE: int = int(os.getenv("JOB_RETRY_BACKOFF_BASE", "10"))

    # Object storage: local (dev/pytest) | s3 (MinIO locally, AWS S3 in prod)
    STORAGE_BACKEND: str = os.getenv("STORAGE_BACKEND", "local")
    S3_ENDPOINT_URL: str = os.getenv("S3_ENDPOINT_URL", "")
    S3_BUCKET: str = os.getenv("S3_BUCKET", "medreport-encrypted")
    S3_ACCESS_KEY: str = os.getenv("S3_ACCESS_KEY", "")
    S3_SECRET_KEY: str = os.getenv("S3_SECRET_KEY", "")
    S3_REGION: str = os.getenv("S3_REGION", "us-east-1")
    S3_PREFIX: str = os.getenv("S3_PREFIX", "reports")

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
    # Serving-path safety (plan §4.1/Task 6): runtime training is off by default;
    # a cache miss disables the head instead of training. ML_HEAD_MODE=shadow
    # logs head output for evaluation without showing it clinically.
    # ML_CALIBRATION_MODE=required disables probability heads without a valid
    # local recalibration map (never silently ships the US prior as local).
    ML_ALLOW_RUNTIME_TRAINING: bool = os.getenv("ML_ALLOW_RUNTIME_TRAINING", "false").lower() == "true"
    ML_HEAD_MODE: str = os.getenv("ML_HEAD_MODE", "shadow")
    ML_CALIBRATION_MODE: str = os.getenv("ML_CALIBRATION_MODE", "required")
    ML_SHAP_ENABLED: bool = os.getenv("ML_SHAP_ENABLED", "true").lower() == "true"
    ML_SEED: int = int(os.getenv("ML_SEED", "20240115"))

    model_config = ConfigDict(case_sensitive=True)

settings = Settings()
