from sqlalchemy import create_engine, text
from sqlalchemy.orm import declarative_base, sessionmaker, Session
from app.core.config import settings

engine = create_engine(
    settings.DATABASE_URL,
    pool_pre_ping=True,
    pool_size=10,
    max_overflow=20
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def set_rls_context(db: Session, user_id: str, role: str):
    """
    Sets PostgreSQL session variables for Row-Level Security (RLS) enforcement.
    Silently skips if SET LOCAL is not applicable (e.g. outside explicit transaction).
    """
    try:
        db.execute(text("SET LOCAL app.current_user_id = :uid"), {"uid": str(user_id)})
        db.execute(text("SET LOCAL app.current_role = :role"), {"role": str(role)})
        db.commit()
    except Exception:
        db.rollback()  # Always rollback so the session stays clean
