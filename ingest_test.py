import sys
import os
sys.path.insert(0, r"c:\Users\web\OneDrive\Desktop\medreport ai\backend")

from app.core.database import SessionLocal
from app.models.entities import Patient, LabReport, AnalysisJob
from app.core.config import settings
from app.core.encryption import encrypt_file_data
from app.services.pipeline_worker import process_report_pipeline

def ingest_samples():
    db = SessionLocal()
    try:
        p1 = db.query(Patient).filter(Patient.hospital_mrn == "MRN-SKIT-2026-9011").first()
        p2 = db.query(Patient).filter(Patient.hospital_mrn == "MRN-SKIT-2026-8042").first()
        
        pdf1 = r"C:\Users\web\OneDrive\Desktop\sample_reports\critical_renal_report.pdf"
        pdf2 = r"C:\Users\web\OneDrive\Desktop\sample_reports\diabetic_lipid_report.pdf"

        for p, pdf_path, fname in [(p1, pdf1, "critical_renal_report.pdf"), (p2, pdf2, "diabetic_lipid_report.pdf")]:
            with open(pdf_path, "rb") as f:
                raw_bytes = f.read()

            enc_bytes = encrypt_file_data(raw_bytes)
            import uuid
            report_id = str(uuid.uuid4())
            stored_path = os.path.join(settings.UPLOAD_DIR, f"{report_id}.enc")
            os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
            with open(stored_path, "wb") as f:
                f.write(enc_bytes)

            report = LabReport(
                report_id=report_id,
                patient_id=p.patient_id,
                uploaded_by=p.user_id,
                file_uri=stored_path,
                original_filename=fname,
                ocr_lang="eng+hin",
                status="QUEUED"
            )
            db.add(report)

            job = AnalysisJob(report_id=report_id, queue_state="PENDING")
            db.add(job)
            db.commit()

            print(f"Running pipeline for {fname}...")
            res = process_report_pipeline(report_id)
            print(f"Result for {fname}:", res)

    finally:
        db.close()

if __name__ == "__main__":
    ingest_samples()
