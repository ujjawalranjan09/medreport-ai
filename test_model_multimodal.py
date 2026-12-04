import sys
sys.path.insert(0, 'backend')
from app.services.gemini_service import gemini_service
from google.genai import types

client = gemini_service._get_client()
img_path = "C:/Users/web/.gemini/antigravity/brain/f8ef1e66-61bb-4cc8-82c8-265adf231a9a/.user_uploaded/media_1795099958291_01be741c.png"

with open(img_path, "rb") as f:
    img_bytes = f.read()

part = types.Part.from_bytes(data=img_bytes, mime_type="image/png")

candidates = [
    "gemini-2.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
    "gemini-3.1-flash-lite-preview",
    "gemini-2.5-flash",
]

for m in candidates:
    try:
        res = client.models.generate_content(
            model=m,
            contents=["What test is shown in this image? Answer in 5 words.", part]
        )
        print(f"[SUCCESS] {m} -> {res.text.strip()}", flush=True)
    except Exception as e:
        print(f"[FAILED] {m} -> {str(e)[:80]}", flush=True)
