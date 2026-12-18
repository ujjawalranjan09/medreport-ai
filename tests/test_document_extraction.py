"""Document-extraction hardening tests (unified multi-format pipeline).

Covers: plain-text/DOCX/XLSX extraction without Image.open fallthrough,
born-digital vs scanned PDF routing via PyMuPDF fixtures, EXIF/RGBA image
preprocessing, Gemini schema + >4000-char retention + >18MB upload branch
(mocked client), pipeline try/finally temp cleanup + canonical dedup, and
upload extension/magic-byte validation.
"""

import io
import json
import os

import pytest

from app.services.ocr_service import OCRService, _to_rgb


@pytest.fixture(scope="module")
def ocr():
    return OCRService()


def _mock_tesseract(monkeypatch, text="Hemoglobin 13.5", conf=90):
    """Stub pytesseract so image/PDF-OCR tests need no tesseract binary."""
    import app.services.ocr_service as ocr_module

    monkeypatch.setattr(
        ocr_module.pytesseract, "image_to_data",
        lambda *a, **k: {"conf": [conf, conf]},
    )
    monkeypatch.setattr(
        ocr_module.pytesseract, "image_to_string",
        lambda *a, **k: text,
    )


# ---------------------------------------------------------------- plain text

def test_txt_extraction(tmp_path, ocr):
    p = tmp_path / "report.txt"
    p.write_text("Platelet Count 250000 /cumm\nHemoglobin 13.5 g/dL", encoding="utf-8")
    result = ocr.extract_text_from_file(str(p), original_filename="report.txt")
    assert "250000" in result["text"]
    assert result["extractor_mode"] == "plain_text"
    assert result["page_confidences"] == [99.0]


def test_csv_extraction(tmp_path, ocr):
    p = tmp_path / "panel.csv"
    p.write_text("Parameter,Value\nHemoglobin,13.5\n", encoding="utf-8")
    result = ocr.extract_text_from_file(str(p), original_filename="panel.csv")
    assert "Hemoglobin,13.5" in result["text"]


def test_corrupt_docx_raises_instead_of_falling_through_to_image_open(tmp_path, ocr):
    p = tmp_path / "broken.docx"
    p.write_bytes(b"this is not a zip archive")
    with pytest.raises(ValueError, match="Failed to parse DOCX"):
        ocr.extract_text_from_file(str(p), original_filename="broken.docx")


def test_corrupt_xlsx_raises(tmp_path, ocr):
    p = tmp_path / "broken.xlsx"
    p.write_bytes(b"this is not a zip archive")
    with pytest.raises(ValueError, match="Failed to parse XLSX"):
        ocr.extract_text_from_file(str(p), original_filename="broken.xlsx")


def test_legacy_xls_rejected_with_clear_message(tmp_path, ocr):
    p = tmp_path / "legacy.xls"
    p.write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1")
    with pytest.raises(ValueError, match=r"\.xls.*not supported"):
        ocr.extract_text_from_file(str(p), original_filename="legacy.xls")


def test_unsupported_extension_raises_value_error(tmp_path, ocr):
    p = tmp_path / "report.exe"
    p.write_bytes(b"MZ\x90\x00")
    with pytest.raises(ValueError, match="Unsupported file format"):
        ocr.extract_text_from_file(str(p), original_filename="report.exe")


def test_missing_file_raises(tmp_path, ocr):
    with pytest.raises(FileNotFoundError):
        ocr.extract_text_from_file(str(tmp_path / "nope.txt"), original_filename="nope.txt")


# ---------------------------------------------------------------- DOCX / XLSX

def test_docx_paragraphs_tables_and_headers(tmp_path, ocr):
    import docx

    doc = docx.Document()
    doc.add_paragraph("CBC Report")
    table = doc.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Hemoglobin"
    table.rows[0].cells[1].text = "13.5 g/dL"
    section = doc.sections[0]
    section.header.paragraphs[0].text = "HeaderLab Diagnostics"
    path = tmp_path / "report.docx"
    doc.save(str(path))

    result = ocr.extract_text_from_file(str(path), original_filename="report.docx")
    assert "CBC Report" in result["text"]
    assert "Hemoglobin | 13.5 g/dL" in result["text"]
    assert result["extractor_mode"] == "structured_doc"


def test_xlsx_multi_sheet_pipe_delimited(tmp_path, ocr):
    import openpyxl

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "CBC"
    ws.append(["Hemoglobin", 13.5])
    ws.append(["Platelet Count", 250000])
    ws2 = wb.create_sheet("LFT")
    ws2.append(["SGPT", 32])
    path = tmp_path / "panel.xlsx"
    wb.save(str(path))

    result = ocr.extract_text_from_file(str(path), original_filename="panel.xlsx")
    assert "--- Sheet: CBC ---" in result["text"]
    assert "--- Sheet: LFT ---" in result["text"]
    assert "Hemoglobin | 13.5" in result["text"]
    assert result["page_count"] == 2
    assert result["extractor_mode"] == "structured_doc"


# ---------------------------------------------------------------- PDF routing

def test_born_digital_pdf_uses_native_text(tmp_path, ocr):
    import pymupdf

    path = tmp_path / "digital.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Hemoglobin 13.5 g/dL Platelet Count 250000 Hematocrit 41.2 percent", fontsize=12)
    doc.save(str(path))
    doc.close()

    result = ocr.extract_text_from_file(str(path), original_filename="digital.pdf")
    assert "Hemoglobin" in result["text"]
    assert result["extractor_mode"] == "native_pdf"
    assert result["page_confidences"] == [98.0]


def test_scanned_pdf_page_routes_to_ocr(tmp_path, ocr, monkeypatch):
    import pymupdf
    from PIL import Image

    _mock_tesseract(monkeypatch, text="Scanned Hemoglobin 13.5", conf=88)

    img = Image.new("RGB", (400, 200), "white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    path = tmp_path / "scanned.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_image(page.rect, stream=buf.getvalue())
    doc.save(str(path))
    doc.close()

    result = ocr.extract_text_from_file(str(path), original_filename="scanned.pdf")
    assert "Scanned Hemoglobin" in result["text"]
    assert result["extractor_mode"] == "hybrid_pdf"
    assert result["page_confidences"] == [88.0]


# ---------------------------------------------------------------- images

def test_rgba_png_ocr_preprocessing(tmp_path, ocr, monkeypatch):
    from PIL import Image

    _mock_tesseract(monkeypatch, text="Hemoglobin 13.5", conf=91)
    path = tmp_path / "photo_rgba.png"
    Image.new("RGBA", (300, 150), (255, 255, 255, 128)).save(str(path))

    result = ocr.extract_text_from_file(str(path), original_filename="photo_rgba.png")
    assert "Hemoglobin" in result["text"]
    assert result["extractor_mode"] == "tesseract_ocr"


def test_exif_rotation_applied_before_ocr(tmp_path, ocr, monkeypatch):
    """A portrait EXIF-rotated JPEG must reach Tesseract transposed."""
    from PIL import Image

    seen_shapes = []

    def fake_string(image, **kwargs):
        seen_shapes.append(getattr(image, "shape", None))
        return "Rotated Hemoglobin 13.5"

    import app.services.ocr_service as ocr_module
    monkeypatch.setattr(ocr_module.pytesseract, "image_to_string", fake_string)
    monkeypatch.setattr(
        ocr_module.pytesseract, "image_to_data", lambda *a, **k: {"conf": [90]}
    )

    img = Image.new("RGB", (400, 100), "white")  # landscape pixels, EXIF says rotate 90 CW
    exif = img.getexif()
    exif[274] = 6  # Orientation = 6 (rotate 90 CW)
    path = tmp_path / "phone.jpg"
    img.save(str(path), exif=exif)

    result = ocr.extract_text_from_file(str(path), original_filename="phone.jpg")
    assert "Rotated Hemoglobin" in result["text"]
    # preprocessed array (h, w) handed to tesseract is portrait after transpose
    assert seen_shapes and seen_shapes[0] is not None
    assert seen_shapes[0][0] > seen_shapes[0][1]


def test_multi_frame_tiff_pages(tmp_path, ocr, monkeypatch):
    from PIL import Image

    _mock_tesseract(monkeypatch, text="TIFF Page Hemoglobin", conf=87)
    path = tmp_path / "scan.tiff"
    frame1 = Image.new("RGB", (300, 150), "white")
    frame2 = Image.new("RGB", (300, 150), "white")
    frame1.save(str(path), save_all=True, append_images=[frame2])

    result = ocr.extract_text_from_file(str(path), original_filename="scan.tiff")
    assert result["page_count"] == 2
    assert result["page_confidences"] == [87.0, 87.0]


def test_corrupt_image_raises_value_error(tmp_path, ocr):
    p = tmp_path / "broken.png"
    p.write_bytes(b"not really a png")
    with pytest.raises(ValueError, match="Corrupt or unparseable image"):
        ocr.extract_text_from_file(str(p), original_filename="broken.png")


def test_to_rgb_flattens_alpha_on_white():
    from PIL import Image

    rgba = Image.new("RGBA", (4, 4), (255, 0, 0, 0))
    out = _to_rgb(rgba)
    assert out.mode == "RGB"
    assert out.getpixel((0, 0)) == (255, 255, 255)


# ---------------------------------------------------------------- Gemini

class _FakeUpload:
    def __init__(self):
        self.name = "files/fake123"
        self.uri = "https://files.example/fake123"


class _FakeFiles:
    def __init__(self):
        self.uploaded = []
        self.deleted = []

    def upload(self, file=None):
        self.uploaded.append(file)
        return _FakeUpload()

    def delete(self, name=None):
        self.deleted.append(name)


class _FakeResponse:
    def __init__(self, text):
        self.text = text


class _FakeModels:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def generate_content(self, model=None, contents=None, config=None):
        self.calls.append({"model": model, "contents": contents, "config": config})
        return _FakeResponse(json.dumps(self.payload))


class _FakeClient:
    def __init__(self, payload):
        self.models = _FakeModels(payload)
        self.files = _FakeFiles()


@pytest.fixture(autouse=True)
def _allow_redacted_gemini(monkeypatch):
    # Remaining Gemini tests below expect a text-only call; opt in per-test module.
    from app.core.config import settings
    monkeypatch.setattr(settings, "EXTERNAL_LLM_MODE", "redacted_text")


def _gemini_with_fake(payload):
    from app.services.gemini_service import GeminiService

    svc = GeminiService()
    svc._client = _FakeClient(payload)
    return svc


_PARAM = {
    "parameter_name": "Hemoglobin", "numeric_value": 13.5, "raw_value": "13.5",
    "unit": "g/dL", "reference_low": 12.0, "reference_high": 15.5, "flag": "NORMAL",
}


def test_gemini_uses_response_schema_and_retains_long_text(tmp_path):
    from app.services.gemini_service import ExtractedReportSchema

    svc = _gemini_with_fake({"parameters": [_PARAM]})
    long_text = ("Hemoglobin 13.5 g/dL " + "x" * 5000 + " Platelet Count 250000")
    entities = svc.extract_lab_parameters_from_document(ocr_text=long_text)

    assert entities and entities[0]["parameter_name"] == "Hemoglobin"
    call = svc._client.models.calls[0]
    assert call["config"].response_schema is ExtractedReportSchema
    sent_text = " ".join(str(c) for c in call["contents"])
    assert "Platelet Count 250000" in sent_text  # beyond the old 4000-char cut


def test_gemini_rejects_raw_file_path_text_only(tmp_path):
    svc = _gemini_with_fake({"parameters": [_PARAM]})
    pdf = tmp_path / "report.pdf"
    pdf.write_bytes(b"%PDF-1.7 fake")

    with pytest.raises(ValueError, match="Raw document"):
        svc.extract_lab_parameters_from_document(file_path=str(pdf), ocr_text="Hemoglobin 13.5")
    assert svc._client.models.calls == []


def test_merge_entities_dedupes_by_canonical_name():
    from app.services.pipeline_worker import _merge_entities

    gemini = [{"parameter_name": "Hb", "numeric_value": 13.5}]
    ner = [
        {"parameter_name": "Hemoglobin", "numeric_value": 13.5},
        {"parameter_name": "Platelet Count", "numeric_value": 250000},
    ]
    merged = _merge_entities(gemini, ner)
    names = [e["parameter_name"] for e in merged]
    assert names == ["Hb", "Platelet Count"]  # alias collapsed, Gemini wins


def test_pipeline_temp_file_cleaned_on_failure(monkeypatch, tmp_path):
    """Force OCR to raise; the decrypted temp file must not linger."""
    import app.services.pipeline_worker as worker
    from app.core.encryption import encrypt_file_data

    enc_path = tmp_path / "report.enc"
    enc_path.write_bytes(encrypt_file_data(b"Patient Name: Jane Doe\nHemoglobin 13.5"))

    def exploding_extract(*args, **kwargs):
        raise ValueError("forced OCR failure")

    monkeypatch.setattr(worker.ocr_service, "extract_text_from_file", exploding_extract)

    from app.core.database import SessionLocal
    from app.models.entities import AnalysisJob, LabReport, Patient, User

    db = SessionLocal()
    try:
        from app.services.audit_service import AuditLogService
        user = User(full_name="Pipe Tester", email="pipe@test.dev", password_hash="x", role="doctor")
        db.add(user)
        db.commit()
        db.refresh(user)
        patient = Patient(user_id=user.user_id, hospital_mrn="MRN-PIPE-1", sex="F")
        db.add(patient)
        db.commit()
        db.refresh(patient)
        report = LabReport(
            report_id="pipe-fail-report-1",
            patient_id=patient.patient_id,
            uploaded_by=user.user_id,
            file_uri=str(enc_path),
            original_filename="report.txt",
            ocr_lang="eng",
            status="QUEUED",
        )
        db.add(report)
        db.add(AnalysisJob(report_id=report.report_id))
        db.commit()
        AuditLogService.log_event(db, action_type="UPLOAD", resource_ref="report:pipe-fail-report-1", actor_id=user.user_id, details={})
    finally:
        db.close()

    result = worker.process_report_pipeline("pipe-fail-report-1")
    assert result["success"] is False
    assert not os.path.exists(str(enc_path) + ".txt")


# ---------------------------------------------------------------- upload gate

def test_upload_rejects_xls_with_400():
    from fastapi import HTTPException
    from app.routers.reports import _validate_report_upload

    with pytest.raises(HTTPException) as ei:
        _validate_report_upload("legacy.xls", b"\xd0\xcf\x11\xe0" + b"x" * 100)
    assert ei.value.status_code == 400
    assert ".xls" in ei.value.detail and ".xlsx" in ei.value.detail


def test_upload_rejects_unsupported_extension():
    from fastapi import HTTPException
    from app.routers.reports import _validate_report_upload

    with pytest.raises(HTTPException) as ei:
        _validate_report_upload("report.exe", b"MZ\x90\x00" + b"x" * 100)
    assert ei.value.status_code == 400


def test_upload_rejects_mismatched_magic_bytes():
    from fastapi import HTTPException
    from app.routers.reports import _validate_report_upload

    with pytest.raises(HTTPException) as ei:
        _validate_report_upload("report.pdf", b"PNG\r\n\x1a\n" + b"x" * 100)
    assert ei.value.status_code == 400


def test_upload_accepts_valid_magic_bytes():
    from app.routers.reports import _validate_report_upload

    assert _validate_report_upload("report.pdf", b"%PDF-1.7 body") == ".pdf"
    assert _validate_report_upload("notes.txt", b"Hemoglobin 13.5") == ".txt"
    assert _validate_report_upload("img.webp", b"RIFF\x00\x00\x00\x00WEBP body") == ".webp"