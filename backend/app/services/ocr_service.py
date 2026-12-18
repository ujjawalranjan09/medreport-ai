import os
import cv2
import numpy as np
from PIL import Image, ImageOps, ImageSequence
import pytesseract
from pdf2image import convert_from_path
from app.core.config import settings


def _to_rgb(pil_img: Image.Image) -> Image.Image:
    """Convert RGBA/LA/P-transparency/CMYK/other modes to plain RGB on white."""
    if pil_img.mode == "RGB":
        return pil_img
    if pil_img.mode in ("RGBA", "LA") or (pil_img.mode == "P" and "transparency" in pil_img.info):
        rgba = pil_img.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.split()[3])
        return background
    return pil_img.convert("RGB")


class OCRService:
    def __init__(self):
        # Configure tesseract binary and tessdata path if present
        if os.path.exists(settings.TESSERACT_CMD):
            pytesseract.pytesseract.tesseract_cmd = settings.TESSERACT_CMD
        self.tessdata_dir = settings.TESSDATA_DIR if os.path.exists(settings.TESSDATA_DIR) else None

    def _is_readable_text(self, text: str) -> bool:
        """Native page text counts as born-digital only if mostly printable."""
        if not text or len(text.strip()) < 10:
            return False
        non_space = [c for c in text if not c.isspace()]
        if not non_space:
            return False
        printable_ratio = sum(1 for c in non_space if c.isprintable()) / len(non_space)
        return printable_ratio >= 0.8

    def preprocess_image(self, img_np: np.ndarray) -> np.ndarray:
        """
        Grayscale conversion, deskewing (capped 0.5 < abs(angle) < 15), noise removal,
        and contrast normalization (FR-7).
        """
        # 1. Grayscale
        if len(img_np.shape) == 3:
            gray = cv2.cvtColor(img_np, cv2.COLOR_BGR2GRAY)
        else:
            gray = img_np
            
        # 2. Denoising / Gaussian Blur
        denoised = cv2.GaussianBlur(gray, (3, 3), 0)
        
        # 3. Contrast Normalization (CLAHE)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        contrast = clahe.apply(denoised)
        
        # 4. Adaptive thresholding for clean binarization
        thresh = cv2.adaptiveThreshold(
            contrast, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )
        
        # 5. Deskew calculation
        coords = np.column_stack(np.where(thresh == 0))
        if len(coords) > 100:
            angle = cv2.minAreaRect(coords)[-1]
            if angle < -45:
                angle = -(90 + angle)
            elif angle > 45:
                angle = 90 - angle
            else:
                angle = -angle
                
            if 0.5 < abs(angle) < 15.0:
                (h, w) = thresh.shape[:2]
                center = (w // 2, h // 2)
                M = cv2.getRotationMatrix2D(center, angle, 1.0)
                rotated = cv2.warpAffine(contrast, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                return rotated
                
        return contrast

    def _ocr_pil_image(self, pil_img: Image.Image, lang: str, tess_config: str) -> tuple[str, float]:
        """EXIF-transpose + mode-normalize a PIL page, then run Tesseract."""
        pil_img = _to_rgb(ImageOps.exif_transpose(pil_img))

        np_img = np.array(pil_img)
        processed_img = self.preprocess_image(np_img)

        try:
            data = pytesseract.image_to_data(
                processed_img,
                lang=lang,
                config=tess_config,
                output_type=pytesseract.Output.DICT
            )
            page_text = pytesseract.image_to_string(processed_img, lang=lang, config=tess_config)
            valid_confs = [int(c) for c in data['conf'] if str(c).isdigit() and int(c) >= 0]
            avg_conf = float(np.mean(valid_confs)) if valid_confs else 85.0
        except Exception:
            page_text = pytesseract.image_to_string(processed_img, lang="eng")
            avg_conf = 80.0

        return page_text, round(avg_conf, 2)

    def extract_text_from_file(self, file_path: str, lang: str = "eng+hin", original_filename: str = "") -> dict:
        """
        Extracts text from PDF, image, DOCX, XLSX, or plain-text files.
        Format branches raise on parse failure instead of falling through
        to Image.open() (which crashed with UnidentifiedImageError).
        Returns extractor_mode + page_confidences provenance alongside text.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        ext = os.path.splitext(original_filename or file_path)[1].lower()
        tess_config = f'--tessdata-dir "{self.tessdata_dir}" --oem 1 --psm 3' if self.tessdata_dir else '--oem 1 --psm 3'

        # 1. Plain text / Markdown / CSV / JSON / TSV files
        if ext in [".txt", ".csv", ".json", ".tsv", ".md"]:
            try:
                content = ""
                for enc in ("utf-8-sig", "utf-8", "latin-1"):
                    try:
                        with open(file_path, encoding=enc) as f:
                            content = f.read()
                        break
                    except UnicodeDecodeError:
                        continue
                else:
                    with open(file_path, encoding="utf-8", errors="ignore") as f:
                        content = f.read()
            except OSError as e:
                raise ValueError(f"Failed to read text document '{ext}': {e}") from e
            return {
                "text": content,
                "confidence": 99.0,
                "page_count": 1,
                "page_confidences": [99.0],
                "extractor_mode": "plain_text",
                "is_flagged": False,
                "qc_reason": None
            }

        # 2. Word documents (.docx): paragraphs + tables + headers/footers
        if ext == ".docx":
            try:
                import docx
                doc = docx.Document(file_path)
                full_text = []
                for p in doc.paragraphs:
                    if p.text.strip():
                        full_text.append(p.text.strip())
                for table in doc.tables:
                    for row in table.rows:
                        row_vals = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                        if row_vals:
                            full_text.append(" | ".join(row_vals))
                for section in doc.sections:
                    for part in (section.header, section.footer):
                        if part:
                            for hp in part.paragraphs:
                                if hp.text.strip():
                                    full_text.append(hp.text.strip())
            except Exception as e:
                raise ValueError(f"Failed to parse DOCX document: {e}") from e
            return {
                "text": "\n".join(full_text),
                "confidence": 98.0,
                "page_count": 1,
                "page_confidences": [98.0],
                "extractor_mode": "structured_doc",
                "is_flagged": False,
                "qc_reason": None
            }

        # 3. Excel spreadsheets. Legacy .xls rejected explicitly: openpyxl
        # cannot read it and no xlrd dependency is bundled.
        if ext == ".xls":
            raise ValueError("Legacy .xls format not supported; please upload .xlsx or .csv instead.")
        if ext == ".xlsx":
            try:
                import openpyxl
                wb = openpyxl.load_workbook(file_path, data_only=True)
                full_text = []
                for sheet in wb.sheetnames:
                    ws = wb[sheet]
                    full_text.append(f"--- Sheet: {sheet} ---")
                    for row in ws.iter_rows(values_only=True):
                        row_items = [str(cell).strip() for cell in row if cell is not None and str(cell).strip()]
                        if row_items:
                            full_text.append(" | ".join(row_items))
            except Exception as e:
                raise ValueError(f"Failed to parse XLSX document: {e}") from e
            return {
                "text": "\n".join(full_text),
                "confidence": 98.0,
                "page_count": len(wb.sheetnames),
                "page_confidences": [98.0] * len(wb.sheetnames),
                "extractor_mode": "structured_doc",
                "is_flagged": False,
                "qc_reason": None
            }

        # 4. PDF: hybrid per-page pipeline via PyMuPDF (no Poppler coupling).
        # Native text >= 40 readable chars wins (98.0); scanned pages render
        # at 250 DPI and go through OpenCV + Tesseract. pdf2image, then
        # pypdf native text, are last-resort fallbacks if pymupdf fails.
        if ext == ".pdf":
            extracted_pages = []
            confidences = []
            page_modes = []
            page_total = 0
            try:
                import pymupdf
                doc = pymupdf.open(file_path)
                for page in doc:
                    native_text = (page.get_text("text") or "").strip()
                    if len(native_text) >= 40 and self._is_readable_text(native_text):
                        extracted_pages.append(native_text)
                        confidences.append(98.0)
                        page_modes.append("native_pdf")
                    else:
                        pix = page.get_pixmap(dpi=250)
                        pil_img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                        p_text, p_conf = self._ocr_pil_image(pil_img, lang=lang, tess_config=tess_config)
                        extracted_pages.append(p_text)
                        confidences.append(p_conf)
                        page_modes.append("tesseract_ocr")
                page_total = len(extracted_pages)
            except Exception:
                try:
                    images = convert_from_path(file_path, dpi=200)
                    for pil_img in images:
                        p_text, p_conf = self._ocr_pil_image(pil_img, lang=lang, tess_config=tess_config)
                        extracted_pages.append(p_text)
                        confidences.append(p_conf)
                        page_modes.append("tesseract_ocr")
                    page_total = len(images)
                except Exception:
                    import pypdf
                    reader = pypdf.PdfReader(file_path)
                    extracted_pages = [page.extract_text() or "" for page in reader.pages]
                    confidences = [92.0] * len(reader.pages)
                    page_modes = ["native_pdf"] * len(reader.pages)
                    page_total = len(reader.pages)

            overall_conf = float(np.mean(confidences)) if confidences else 0.0
            is_flagged = overall_conf < 75.0
            extractor_mode = "native_pdf" if page_modes and all(m == "native_pdf" for m in page_modes) else "hybrid_pdf"
            return {
                "text": "\n\n--- Page Break ---\n\n".join(extracted_pages),
                "confidence": round(overall_conf, 2),
                "page_count": page_total,
                "page_confidences": confidences,
                "extractor_mode": extractor_mode,
                "is_flagged": is_flagged,
                "qc_reason": f"Low OCR confidence ({overall_conf:.1f}% < 75.0%)" if is_flagged else None
            }

        # 5. Images (PNG/JPG/JPEG/WEBP/TIF/TIFF/BMP), incl. multi-frame TIFF
        if ext in [".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"]:
            extracted_pages = []
            confidences = []
            try:
                with Image.open(file_path) as img:
                    for frame in ImageSequence.Iterator(img):
                        p_text, p_conf = self._ocr_pil_image(frame.copy(), lang=lang, tess_config=tess_config)
                        extracted_pages.append(p_text)
                        confidences.append(p_conf)
            except Exception as e:
                raise ValueError(f"Corrupt or unparseable image file '{ext}': {e}") from e

            overall_conf = float(np.mean(confidences)) if confidences else 0.0
            is_flagged = overall_conf < 75.0
            return {
                "text": "\n\n--- Page Break ---\n\n".join(extracted_pages),
                "confidence": round(overall_conf, 2),
                "page_count": len(extracted_pages),
                "page_confidences": confidences,
                "extractor_mode": "tesseract_ocr",
                "is_flagged": is_flagged,
                "qc_reason": f"Low OCR confidence ({overall_conf:.1f}% < 75.0%)" if is_flagged else None
            }

        # 6. Unsupported extension: explicit error, never Image.open() fallthrough
        raise ValueError(f"Unsupported file format: '{ext}'")
