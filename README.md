# MedReport AI: AI-Based Medical Report Analysis & Risk Scoring
**Project ID:** 2026-27-AIML-25  
**Institution:** Swami Keshwanand Institute of Technology, Management & Gramothan (SKIT), Jaipur  
**Affiliation:** Rajasthan Technical University (RTU), Kota  
**Session:** 2026-27  

---

## 📌 Overview
**MedReport AI** is a production-grade artificial intelligence platform engineered to transform unstructured laboratory reports (CBC, lipid profiles, blood glucose, and renal function tests) into structured, risk-scored clinical summaries with explainable AI (XAI) and standards-compliant interoperability.

### 👥 Project Team & Mentorship
- **Mentor:** Hari Mohan Bhati (Dept. of Information Technology)
- **Coordinator:** Dr. Priyanka Yadav (Dept. of Information Technology)
- **Student Team:**
  - Ujjawal Ranjan (23ESKIT179)
  - Suffiyan Khan (23ESKIT169)
  - Sumit Saini (23ESKIT170)
  - Yash Goyal (23ESKIT187)

---

## 🏗️ Architecture & Modules (Compliant with SRS v1.0)

1. **Module 1: Secure Ingestion & Bilingual Hindi-English OCR**
   - Supports PDF, PNG, and JPEG formats (up to 20MB) with MIME and header validation.
   - Encrypted at rest using **AES-256-GCM**.
   - Image deskewing, noise reduction, and contrast normalization via **OpenCV**.
   - Text extraction powered by **Tesseract 5.4** configured with `eng+hin` bilingual language models.
   - Automatic QC flagging for confidence < 75%.

2. **Module 2: PHI De-Identification & DPDP Act 2023 Compliance**
   - Detects and tokenizes Protected Health Information (Names, Mobile Numbers, Aadhaar, ABHA tokens, DOB, Pincodes) prior to ML inference.
   - Purpose-scoped consent tracking and revocation workflows.
   - Isolated token vault for authorized clinical re-identification.

3. **Module 3: Clinical NER & Terminology Normalization**
   - Fine-tuned **BioClinicalBERT** architecture for clinical entity extraction.
   - Normalization against standard terminologies: **ICD-10** (diagnoses), **SNOMED CT / LOINC** (clinical findings and observations), and **RxNorm** (medications).
   - Character offset tracking linking back to the source text.

4. **Module 4: Hybrid Risk Scoring & SHAP TreeExplainer**
   - **Deterministic Clinical Panic Rules** ($R_{rule}$): Immediate detection of acute life-threatening emergencies (e.g. Potassium $\ge 6.2$ mEq/L, Creatinine $\ge 4.0$ mg/dL, Fasting Sugar $\le 50$ mg/dL).
   - **XGBoost Classifier** ($P_{xgb}$): Multi-feature risk probability calibrated over retrospective patient laboratory profiles.
   - **Composite Risk Scoring Formula**:
     $$S = \min\left(100, \max\left(R_{rule}, \alpha R_{rule} + (1 - \alpha)(100 \cdot P_{xgb})\right)\right)$$
   - Four Calibrated Tiers: **Low** (0-25), **Moderate** (26-50), **High** (51-75), **Critical** (76-100).
   - **SHAP (TreeExplainer)**: Visual breakdown of exact marginal biomarker contributions for every prediction.
   - Real-time **WebSocket critical alerts** dispatched to clinicians.

5. **Module 5: Multi-Role Dashboards & Interoperability**
   - **Doctor Dashboard**: Prioritized patient risk queues, structured lab tables, SHAP waterfall charts, and clinical verification sign-off notes.
   - **Laboratory Staff Dashboard**: Asynchronous ingestion queue, confidence monitor, and low-confidence manual QC review.
   - **Patient Portal**: Plain-language summaries, normal/abnormal flags, DPDP consent management, and longitudinal biomarker tracking (HbA1c, LDL, Creatinine, etc.).
   - **HL7 FHIR R4 Export**: Aligned with the **Ayushman Bharat Digital Mission (ABDM)** `DiagnosticReportLab` and `Observation` profiles.

6. **Module 6: Governance & Cryptographic Hash-Chained Audit Logs**
   - Append-only audit table with SHA-256 hash chaining:
     $$\text{record\_hash} = \text{SHA256}(\text{prev\_hash} \parallel \text{payload})$$
   - Real-time cryptographic integrity verification endpoint to detect tampering or unauthorized modifications.

---

## 🚀 Quickstart & Running Instructions

### 1. Prerequisites
- Python 3.11+
- Node.js 20+ & npm
- PostgreSQL 16+ (running on `localhost:5432`)
- Tesseract OCR 5.4+ with bilingual `eng+hin` models

### 2. Backend Setup
```powershell
# In the project root
$env:PYTHONPATH="backend"
python -m pip install -r requirements.txt

# Run database seed (creates tables, users, patients, and consent records)
python -c "import sys; sys.path.insert(0, 'backend'); import seed_data; seed_data.seed()"

# Start FastAPI server
python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload
```

### 3. Frontend Setup
```powershell
cd frontend
npm install
npm run dev
```
Open [http://localhost:5173](http://localhost:5173) in your browser.

### 4. Running Automated Tests
```powershell
python -m pytest tests\test_pipeline.py -v
```
All 6 core modules pass 100% with automated verification.

---

## 🔒 Default Demo Credentials
| Role | Email | Password |
|---|---|---|
| **Doctor / Clinician** | `doctor@medreport.ai` | `doctor123` |
| **Lab Staff** | `lab@medreport.ai` | `lab123` |
| **Patient (Critical Profile)** | `ramesh.kumar@gmail.com` | `patient123` |
| **Patient (Diabetic Profile)** | `sunita.verma@gmail.com` | `patient123` |
