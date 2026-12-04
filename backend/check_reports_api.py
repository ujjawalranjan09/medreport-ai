import requests

token = requests.post('http://127.0.0.1:8001/api/v1/auth/login', json={'email':'doctor@medreport.ai','password':'doctor123'}).json()['access_token']
headers = {'Authorization': f'Bearer {token}'}
reports = requests.get('http://127.0.0.1:8001/api/v1/reports', headers=headers).json()

print(f"Total reports: {len(reports)}")
for idx, rep in enumerate(reports):
    rep_id = rep['report_id']
    resp = requests.get(f'http://127.0.0.1:8001/api/v1/reports/{rep_id}', headers=headers)
    if resp.status_code != 200:
        print(f"[{idx}] Error {resp.status_code}: {resp.text[:200]}")
        continue
    details = resp.json()
    entities = details.get('entities', [])
    pred = details.get('dengue_prediction')
    pred_summary = f"Grade {pred.get('predicted_grade')} ({pred.get('severity_label')}), Conf: {pred.get('confidence')}%" if pred else "None"
    print(f"[{idx}] {rep.get('original_filename')} | Entities: {len(entities)} | DengueNet: {pred_summary}")
