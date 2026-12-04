import os
import sys
import requests

sys.path.insert(0, 'backend')
from app.services.gemini_service import gemini_service
from app.ml.disease_ml_service import disease_ml_service

IMG1_PATH = r"C:\Users\web\.gemini\antigravity\brain\f8ef1e66-61bb-4cc8-82c8-265adf231a9a\.user_uploaded\media_1795099945798_00a7bcd7.png"
IMG2_PATH = r"C:\Users\web\.gemini\antigravity\brain\f8ef1e66-61bb-4cc8-82c8-265adf231a9a\.user_uploaded\media_1795099958291_01be741c.png"

print("="*80, flush=True)
print("PROCESSING USER'S TWO NEW CLINICAL IMAGES", flush=True)
print("="*80, flush=True)

# 1. Gemini Extraction on Image 1 (Longitudinal CBC + Hepatic Table)
print("\n>>> EXTRACTING IMAGE 1 (Hematology & Biochemistry Time-Series Table)...", flush=True)
res1 = gemini_service.extract_lab_parameters_from_document(IMG1_PATH, "image/png")
print(f"Extracted {len(res1)} parameters from Image 1:", flush=True)
for r in res1:
    print(f"  * {r['parameter_name']}: {r['numeric_value']} {r['unit']} (raw: '{r['raw_value']}', flag: {r['flag']})", flush=True)

# 2. Gemini Extraction on Image 2 (Dengue Serology Report)
print("\n>>> EXTRACTING IMAGE 2 (Dengue Serology: IgM & NS1)...", flush=True)
res2 = gemini_service.extract_lab_parameters_from_document(IMG2_PATH, "image/png")
print(f"Extracted {len(res2)} parameters from Image 2:", flush=True)
for r in res2:
    print(f"  * {r['parameter_name']}: {r['numeric_value']} {r['unit']} (raw: '{r['raw_value']}', flag: {r['flag']})", flush=True)

# 3. Model Prediction for Image 1 (Severe Thrombocytopenia & Acute Hepatitis)
print("\n" + "="*80, flush=True)
print(">>> DENGUENET V5 PREDICTION FOR IMAGE 1 (Platelets 16,000, AST 7082, ALT 2129):", flush=True)
pred1 = disease_ml_service.run_inference(entities=res1)
print(f"Model:           {pred1['model_version']}", flush=True)
print(f"Active Router:   {pred1['active_expert']}", flush=True)
print(f"WHO Grade:       WHO Grade {pred1['predicted_grade']} ({pred1['severity_label']})", flush=True)
print(f"Confidence:      {pred1['confidence']}%", flush=True)
print(f"Overall Risk:    {pred1['overall_risk']}", flush=True)
print(f"Panic Alerts:    {pred1['panic_alerts']}", flush=True)
print(f"Clinical Ratios: {pred1['clinical_ratios']}", flush=True)
print(f"SHAP Drivers:    {pred1['shap_explanations'][:4]}", flush=True)

# 4. Model Prediction for Image 2 (Serology: Dengue IgM Positive 8.41, NS1 Negative)
print("\n" + "="*80, flush=True)
print(">>> DENGUENET V5 PREDICTION FOR IMAGE 2 (Dengue IgM 8.41 POSITIVE, NS1 0.01 NEGATIVE):", flush=True)
pred2 = disease_ml_service.run_inference(entities=res2)
print(f"Model:           {pred2['model_version']}", flush=True)
print(f"Active Router:   {pred2['active_expert']}", flush=True)
print(f"WHO Grade:       WHO Grade {pred2['predicted_grade']} ({pred2['severity_label']})", flush=True)
print(f"Confidence:      {pred2['confidence']}%", flush=True)
print(f"Overall Risk:    {pred2['overall_risk']}", flush=True)
print(f"Panic Alerts:    {pred2['panic_alerts']}", flush=True)

# 5. Combined Prediction: What happens when the patient has both Image 1 + Image 2
print("\n" + "="*80, flush=True)
print(">>> COMBINED CLINICAL PREDICTION (Image 1 CBC/LFT + Image 2 Serology):", flush=True)
combined_entities = res1 + res2
pred_combined = disease_ml_service.run_inference(entities=combined_entities)
print(f"Model:           {pred_combined['model_version']}", flush=True)
print(f"Active Router:   {pred_combined['active_expert']}", flush=True)
print(f"WHO Grade:       WHO Grade {pred_combined['predicted_grade']} ({pred_combined['severity_label']})", flush=True)
print(f"Confidence:      {pred_combined['confidence']}%", flush=True)
print(f"Panic Alerts:    {pred_combined['panic_alerts']}", flush=True)
print(f"Clinical Ratios: {pred_combined['clinical_ratios']}", flush=True)

# 6. Upload both images to the live server at http://127.0.0.1:8001
print("\n" + "="*80, flush=True)
print(">>> UPLOADING TO LIVE SERVER API (http://127.0.0.1:8001)...", flush=True)
login_res = requests.post(
    'http://127.0.0.1:8001/api/v1/auth/login',
    json={'email': 'doctor@medreport.ai', 'password': 'doctor123'}
).json()
token = login_res['access_token']
headers = {'Authorization': f'Bearer {token}'}
patients = requests.get('http://127.0.0.1:8001/api/v1/clinical/patients', headers=headers).json()
p_id = patients[0]['patient_id']

with open(IMG1_PATH, 'rb') as f1:
    r1 = requests.post(
        'http://127.0.0.1:8001/api/v1/reports/upload',
        headers=headers,
        files={'file': ('patient_cbc_lft_trajectory.png', f1, 'image/png')},
        data={'patient_id': p_id, 'ocr_lang': 'eng+hin'}
    ).json()

with open(IMG2_PATH, 'rb') as f2:
    r2 = requests.post(
        'http://127.0.0.1:8001/api/v1/reports/upload',
        headers=headers,
        files={'file': ('patient_dengue_serology_igm.png', f2, 'image/png')},
        data={'patient_id': p_id, 'ocr_lang': 'eng+hin'}
    ).json()

print(f"Live Upload R1: {r1['report_id']} | Live Upload R2: {r2['report_id']}", flush=True)
