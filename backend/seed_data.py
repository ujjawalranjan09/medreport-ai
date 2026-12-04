import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from app.core.database import SessionLocal
from app.models.entities import User, Patient, ConsentRecord
from app.core.security import get_password_hash
from app.services.audit_service import AuditLogService

def seed():
    db = SessionLocal()
    try:
        print("Seeding demo accounts and mock patient data...")
        
        # 1. Doctor Account
        doc = db.query(User).filter(User.email == "doctor@medreport.ai").first()
        if not doc:
            doc = User(
                full_name="Dr. Sumit Saini",
                email="doctor@medreport.ai",
                password_hash=get_password_hash("doctor123"),
                role="doctor"
            )
            db.add(doc)
            db.flush()
            AuditLogService.log_event(db, "SEED", f"user:{doc.user_id}", doc.user_id, {"note": "Doctor seeded"})

        # 2. Lab Staff Account
        lab = db.query(User).filter(User.email == "lab@medreport.ai").first()
        if not lab:
            lab = User(
                full_name="Ujjawal Ranjan (Lead Lab Technician)",
                email="lab@medreport.ai",
                password_hash=get_password_hash("lab123"),
                role="lab_staff"
            )
            db.add(lab)
            db.flush()
            AuditLogService.log_event(db, "SEED", f"user:{lab.user_id}", lab.user_id, {"note": "Lab staff seeded"})

        # 3. Patient 1: Critical Case (Hyperkalemia + Renal Impairment)
        p1_user = db.query(User).filter(User.email == "ramesh.kumar@gmail.com").first()
        if not p1_user:
            p1_user = User(
                full_name="Ramesh Kumar Sharma",
                email="ramesh.kumar@gmail.com",
                password_hash=get_password_hash("patient123"),
                role="patient"
            )
            db.add(p1_user)
            db.flush()
            
            p1 = Patient(
                user_id=p1_user.user_id,
                dob_year=1968,
                sex="Male",
                hospital_mrn="MRN-SKIT-2026-9011",
                abha_token="91-2345-6789-0123@abdm"
            )
            db.add(p1)
            db.flush()

            c1 = ConsentRecord(
                patient_id=p1.patient_id,
                purpose_code="CLINICAL_ANALYSIS_RISK_TRIAGE",
                status="GRANTED"
            )
            db.add(c1)
            AuditLogService.log_event(db, "SEED", f"patient:{p1.patient_id}", p1_user.user_id, {"note": "Patient Ramesh seeded"})

        # 4. Patient 2: Diabetic & Lipid Profile Tracking
        p2_user = db.query(User).filter(User.email == "sunita.verma@gmail.com").first()
        if not p2_user:
            p2_user = User(
                full_name="Sunita Verma",
                email="sunita.verma@gmail.com",
                password_hash=get_password_hash("patient123"),
                role="patient"
            )
            db.add(p2_user)
            db.flush()
            
            p2 = Patient(
                user_id=p2_user.user_id,
                dob_year=1978,
                sex="Female",
                hospital_mrn="MRN-SKIT-2026-8042",
                abha_token="91-4567-8901-2345@abdm"
            )
            db.add(p2)
            db.flush()

            c2 = ConsentRecord(
                patient_id=p2.patient_id,
                purpose_code="CLINICAL_ANALYSIS_RISK_TRIAGE",
                status="GRANTED"
            )
            db.add(c2)
            AuditLogService.log_event(db, "SEED", f"patient:{p2.patient_id}", p2_user.user_id, {"note": "Patient Sunita seeded"})

        db.commit()
        print("Demo database successfully seeded!")
    except Exception as e:
        db.rollback()
        print("Seed error:", e)
    finally:
        db.close()

if __name__ == "__main__":
    seed()
