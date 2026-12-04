import time
import requests

# 1. Login as doctor
login_res = requests.post(
    'http://127.0.0.1:8001/api/v1/auth/login',
    json={'email': 'doctor@medreport.ai', 'password': 'doctor123'}
).json()
token = login_res['access_token']
headers = {'Authorization': f'Bearer {token}'}

# 2. Get first patient ID
patients = requests.get('http://127.0.0.1:8001/api/v1/clinical/patients', headers=headers).json()
patient_id = patients[0]['patient_id']
print(f"Uploading for Patient: {patients[0]['full_name']} (ID: {patient_id})")

# 3. Upload report
with open('sample_dengue_report.txt', 'rb') as f:
    files = {'file': ('metropolis_dengue_panel.txt', f, 'text/plain')}
    data = {'patient_id': patient_id, 'ocr_lang': 'eng+hin'}
    upload_res = requests.post(
        'http://127.0.0.1:8001/api/v1/reports/upload',
        headers=headers,
        files=files,
        data=data
    ).json()

report_id = upload_res['report_id']
print(f"Report uploaded successfully! Report ID: {report_id}")
print("Waiting for async analysis pipeline (Gemini Extraction -> DengueNet v5 Prediction)...")

# 4. Poll until completed (up to 20 seconds)
for i in range(15):
    time.sleep(2)
    details = requests.get(f'http://127.0.0.1:8001/api/v1/reports/{report_id}', headers=headers).json()
    status = details.get('status')
    print(f"Status at {i*2+2}s: {status}")
    if status in ['COMPLETED', 'MANUAL_REVIEW']:
        print("\n" + "="*70)
        print("PIPELINE COMPLETED!")
        print("="*70)
        print(f"Extracted Entities Count: {len(details.get('entities', []))}")
        for e in details.get('entities', []):
            print(f"   - {e['parameter_name']}: {e['numeric_value']} {e['unit']} ({e['flag']})")
        
        dengue_pred = details.get('dengue_prediction') or {}
        print("\n" + "-"*70)
        print("DENGUENET V5 AI PREDICTION:")
        print(f"Model Version:     {dengue_pred.get('model_version')}")
        print(f"Predicted Grade:   WHO Grade {dengue_pred.get('predicted_grade')} ({dengue_pred.get('severity_label')})")
        print(f"Calibrated Conf:   {dengue_pred.get('confidence')}%")
        print(f"Active Router:     {dengue_pred.get('active_expert')}")
        print(f"Overall Risk:      {dengue_pred.get('overall_risk')}")
        print(f"Panic Alerts:      {dengue_pred.get('panic_alerts')}")
        print(f"Clinical Ratios:   {dengue_pred.get('clinical_ratios')}")
        print(f"SHAP Explanations: {len(dengue_pred.get('shap_explanations', []))} features")
        for s in dengue_pred.get('shap_explanations', [])[:4]:
            print(f"   * {s['feature']} = {s['value']} (SHAP: {s['shap_value']}, {s['direction']})")
        print("="*70)
        break
