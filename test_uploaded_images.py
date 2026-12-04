import os
import sys
import time
import requests

# Add backend to path
sys.path.insert(0, os.path.abspath('backend'))

from app.services.gemini_service import gemini_service
from app.ml.disease_ml_service import disease_ml_service

IMG1_PATH = r"C:\Users\web\.gemini\antigravity\brain\f8ef1e66-61bb-4cc8-82c8-265adf231a9a\.user_uploaded\media_1795099373585_e473a886.jpg"
IMG2_PATH = r"C:\Users\web\.gemini\antigravity\brain\f8ef1e66-61bb-4cc8-82c8-265adf231a9a\.user_uploaded\media_1795099373730_f839d918.jpg"

print("="*80)
print("TESTING 2 UPLOADED CLINICAL REPORT IMAGES")
print("="*80)

# Step 1: Direct Gemini Multimodal Extraction Test on both images
print("\n>>> STEP 1: Direct Gemini 2.5 Flash Extraction on Image 1 (Pathology/CBC/Dengue Form)...")
img1_entities = gemini_service.extract_lab_parameters_from_document(
    file_path=IMG1_PATH,
    mime_type="image/jpeg",
    ocr_text="सैटेलाइट चिकित्सालय, भरतपुर INVESTIGATION REPORT FORM PATHOLOGY"
)
print(f"Image 1 extracted entities count: {len(img1_entities)}")
for e in img1_entities:
    print(f"  - {e['parameter_name']}: raw='{e['raw_value']}', numeric={e['numeric_value']} {e['unit']} ({e['flag']})")

print("\n>>> STEP 1 (cont): Direct Gemini 2.5 Flash Extraction on Image 2 (Biochemistry Form)...")
img2_entities = gemini_service.extract_lab_parameters_from_document(
    file_path=IMG2_PATH,
    mime_type="image/jpeg",
    ocr_text="मुख्यमंत्री निःशुल्क जाँच योजना राजकीय सेटेलाइट चिकित्सालय, भरतपुर BIOCHEMISTRY"
)
print(f"Image 2 extracted entities count: {len(img2_entities)}")
for e in img2_entities:
    print(f"  - {e['parameter_name']}: raw='{e['raw_value']}', numeric={e['numeric_value']} {e['unit']} ({e['flag']})")

# Step 2: Upload both to the live running server API
print("\n" + "="*80)
print(">>> STEP 2: Uploading Both Images to Live Running Backend API (http://127.0.0.1:8001)...")
login_res = requests.post(
    'http://127.0.0.1:8001/api/v1/auth/login',
    json={'email': 'doctor@medreport.ai', 'password': 'doctor123'}
).json()
token = login_res['access_token']
headers = {'Authorization': f'Bearer {token}'}

patients = requests.get('http://127.0.0.1:8001/api/v1/clinical/patients', headers=headers).json()
patient_id = patients[0]['patient_id']

# Upload Image 1
with open(IMG1_PATH, 'rb') as f1:
    up1 = requests.post(
        'http://127.0.0.1:8001/api/v1/reports/upload',
        headers=headers,
        files={'file': ('bharatpur_pathology_cbc_form.jpg', f1, 'image/jpeg')},
        data={'patient_id': patient_id, 'ocr_lang': 'eng+hin'}
    ).json()
report1_id = up1['report_id']
print(f"Image 1 Uploaded successfully! Report ID: {report1_id}")

# Upload Image 2
with open(IMG2_PATH, 'rb') as f2:
    up2 = requests.post(
        'http://127.0.0.1:8001/api/v1/reports/upload',
        headers=headers,
        files={'file': ('bharatpur_biochemistry_form.jpg', f2, 'image/jpeg')},
        data={'patient_id': patient_id, 'ocr_lang': 'eng+hin'}
    ).json()
report2_id = up2['report_id']
print(f"Image 2 Uploaded successfully! Report ID: {report2_id}")

# Process synchronously to ensure completion
from app.services.pipeline_worker import process_report_pipeline
print("\nRunning pipeline on Image 1...")
p1_res = process_report_pipeline(report1_id)
print(f"Image 1 Pipeline Result: {p1_res}")

print("\nRunning pipeline on Image 2...")
p2_res = process_report_pipeline(report2_id)
print(f"Image 2 Pipeline Result: {p2_res}")

# Fetch full report details from API
print("\n" + "="*80)
print(">>> STEP 3: Querying Processed Results from Live API...")
rep1_details = requests.get(f'http://127.0.0.1:8001/api/v1/reports/{report1_id}', headers=headers).json()
rep2_details = requests.get(f'http://127.0.0.1:8001/api/v1/reports/{report2_id}', headers=headers).json()

print(f"\n--- REPORT 1 API DETAILS ({rep1_details['original_filename']}) ---")
print(f"Status: {rep1_details.get('status')}")
print(f"QC Flagged: {rep1_details.get('qc_flagged')} (Reason: {rep1_details.get('qc_reason')})")
print(f"Entities Count: {len(rep1_details.get('entities', []))}")
dengue1 = rep1_details.get('dengue_prediction') or {}
print(f"Dengue Prediction: Model={dengue1.get('model_version')}, Grade={dengue1.get('predicted_grade')}, Severity={dengue1.get('severity_label')}, Confidence={dengue1.get('confidence')}%")

print(f"\n--- REPORT 2 API DETAILS ({rep2_details['original_filename']}) ---")
print(f"Status: {rep2_details.get('status')}")
print(f"QC Flagged: {rep2_details.get('qc_flagged')} (Reason: {rep2_details.get('qc_reason')})")
print(f"Entities Count: {len(rep2_details.get('entities', []))}")
dengue2 = rep2_details.get('dengue_prediction') or {}
print(f"Dengue Prediction: Model={dengue2.get('model_version')}, Grade={dengue2.get('predicted_grade')}, Severity={dengue2.get('severity_label')}, Confidence={dengue2.get('confidence')}%")

# Step 4: Testing what DengueNet v5 outputs when filled clinical test values are entered for these forms
print("\n" + "="*80)
print(">>> STEP 4: Direct Model Simulation (What happens when values are filled into these Bharatpur templates)")
print("="*80)
filled_test_entities = [
    {"entity_type": "LAB_PARAMETER", "parameter_name": "Platelet Count", "numeric_value": 31000.0, "unit": "/cumm"},
    {"entity_type": "LAB_PARAMETER", "parameter_name": "Hematocrit", "numeric_value": 48.0, "unit": "%"},
    {"entity_type": "LAB_PARAMETER", "parameter_name": "WBC Count", "numeric_value": 3200.0, "unit": "/cumm"},
    {"entity_type": "LAB_PARAMETER", "parameter_name": "Hemoglobin", "numeric_value": 15.0, "unit": "g/dL"},
    {"entity_type": "LAB_PARAMETER", "parameter_name": "NS1 Antigen", "numeric_value": 1.0, "unit": "index"},
    {"entity_type": "LAB_PARAMETER", "parameter_name": "SGOT", "numeric_value": 135.0, "unit": "U/L"},
    {"entity_type": "LAB_PARAMETER", "parameter_name": "SGPT", "numeric_value": 110.0, "unit": "U/L"},
]
v5_sim = disease_ml_service.run_inference(entities=filled_test_entities)
print(f"Simulated Model Version:  {v5_sim['model_version']}")
print(f"Simulated Active Router:  {v5_sim['active_expert']}")
print(f"Simulated WHO Grade:      WHO Grade {v5_sim['predicted_grade']} ({v5_sim['severity_label']})")
print(f"Simulated Confidence:     {v5_sim['confidence']}%")
print(f"Simulated Ratios:         {v5_sim['clinical_ratios']}")
print(f"Simulated Panic Alerts:   {v5_sim['panic_alerts']}")
