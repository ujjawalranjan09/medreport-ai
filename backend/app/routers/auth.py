from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from app.core.database import get_db
from app.core.security import verify_password, get_password_hash, create_access_token
from app.models.entities import User, Patient, ConsentRecord
from app.schemas.schemas import UserRegister, UserLogin, TokenResponse
from app.services.audit_service import AuditLogService
from app.core.deps import get_current_user

router = APIRouter(prefix="/auth", tags=["Authentication & RLS"])

@router.post("/register", response_model=TokenResponse)
def register(user_in: UserRegister, db: Session = Depends(get_db)):
    existing = db.query(User).filter(User.email == user_in.email).first()
    if existing:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email already registered in system."
        )

    # 1. Create User
    new_user = User(
        full_name=user_in.full_name,
        email=user_in.email,
        password_hash=get_password_hash(user_in.password),
        role=user_in.role.lower()
    )
    db.add(new_user)
    db.flush()

    # 2. If Patient, create Patient profile and initial default consent
    patient_id = None
    if user_in.role.lower() == "patient":
        patient = Patient(
            user_id=new_user.user_id,
            dob_year=user_in.dob_year or 1992,
            sex=user_in.sex or "Other",
            hospital_mrn=user_in.hospital_mrn or f"MRN-{new_user.user_id[:8].upper()}",
            abha_token=user_in.abha_token or f"91-{new_user.user_id[:4]}-4567-8901"
        )
        db.add(patient)
        db.flush()
        patient_id = patient.patient_id

        # DPDP Act 2023 Explicit Consent (FR-11)
        consent = ConsentRecord(
            patient_id=patient.patient_id,
            purpose_code="CLINICAL_ANALYSIS_RISK_TRIAGE",
            status="GRANTED"
        )
        db.add(consent)

    db.commit()
    db.refresh(new_user)

    # Audit log user registration
    AuditLogService.log_event(
        db,
        action_type="REGISTER",
        resource_ref=f"user:{new_user.user_id}",
        actor_id=new_user.user_id,
        details={"email": new_user.email, "role": new_user.role}
    )

    access_token = create_access_token(subject=new_user.user_id, role=new_user.role)
    return {
        "access_token": access_token,
        "token_type": "bearer",
        "user": {
            "user_id": new_user.user_id,
            "full_name": new_user.full_name,
            "email": new_user.email,
            "role": new_user.role,
            "patient_id": patient_id
        }
    }

@router.post("/login", response_model=TokenResponse)
def login(login_in: UserLogin, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == login_in.email).first()
    if not user or not verify_password(login_in.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    patient_id = user.patient_profile.patient_id if user.patient_profile else None

    # Audit log login
    AuditLogService.log_event(
        db,
        action_type="LOGIN",
        resource_ref=f"user:{user.user_id}",
        actor_id=user.user_id,
        details={"role": user.role}
    )

    access_token = create_access_token(subject=user.user_id, role=user.role)
    return {
        "access_token": access_token,
        "token_type": "bearer",
        "user": {
            "user_id": user.user_id,
            "full_name": user.full_name,
            "email": user.email,
            "role": user.role,
            "patient_id": patient_id
        }
    }

@router.get("/me")
def get_me(current_user: User = Depends(get_current_user)):
    return {
        "user_id": current_user.user_id,
        "full_name": current_user.full_name,
        "email": current_user.email,
        "role": current_user.role,
        "patient_id": current_user.patient_profile.patient_id if current_user.patient_profile else None
    }
