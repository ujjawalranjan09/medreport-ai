import sys
sys.path.insert(0, 'backend')
from app.services.gemini_service import gemini_service

client = gemini_service._get_client()

candidates = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
    "gemini-flash-lite-latest",
    "gemini-flash-latest",
    "gemini-2.5-flash",
]

for model in candidates:
    try:
        resp = client.models.generate_content(model=model, contents="Say OK")
        print(f"[SUCCESS] {model}: {resp.text.strip()}", flush=True)
    except Exception as e:
        err_msg = str(e)
        if "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg:
            status = "429 QUOTA EXHAUSTED"
        elif "404" in err_msg or "NOT_FOUND" in err_msg:
            status = "404 NOT FOUND"
        else:
            status = f"ERROR: {err_msg[:60]}"
        print(f"[{status}] {model}", flush=True)
