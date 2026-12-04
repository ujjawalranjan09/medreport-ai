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

    class Config:
        case_sensitive = True

settings = Settings()
