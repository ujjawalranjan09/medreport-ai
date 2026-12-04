import sys
import os

sys.path.insert(0, 'backend')
from app.services.gemini_service import gemini_service

p1 = "C:/Users/web/.gemini/antigravity/brain/f8ef1e66-61bb-4cc8-82c8-265adf231a9a/.user_uploaded/media_1795099373585_e473a886.jpg"
p2 = "C:/Users/web/.gemini/antigravity/brain/f8ef1e66-61bb-4cc8-82c8-265adf231a9a/.user_uploaded/media_1795099373730_f839d918.jpg"

print("--- ANALYZING IMAGE 1 ---", flush=True)
res1 = gemini_service.extract_lab_parameters_from_document(p1, "image/jpeg")
print(f"Extracted {len(res1)} items from Image 1:", flush=True)
for r in res1:
    print(f"  * {r['parameter_name']}: numeric={r['numeric_value']}, raw='{r['raw_value']}', unit='{r['unit']}'", flush=True)

print("\n--- ANALYZING IMAGE 2 ---", flush=True)
res2 = gemini_service.extract_lab_parameters_from_document(p2, "image/jpeg")
print(f"Extracted {len(res2)} items from Image 2:", flush=True)
for r in res2:
    print(f"  * {r['parameter_name']}: numeric={r['numeric_value']}, raw='{r['raw_value']}', unit='{r['unit']}'", flush=True)
