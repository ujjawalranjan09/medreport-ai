import os
import cv2
import numpy as np
from PIL import Image
import pytesseract
from pdf2image import convert_from_path
from app.core.config import settings

class OCRService:
    def __init__(self):
        # Configure tesseract binary and tessdata path if present
        if os.path.exists(settings.TESSERACT_CMD):
            pytesseract.pytesseract.tesseract_cmd = settings.TESSERACT_CMD
        self.tessdata_dir = settings.TESSDATA_DIR if os.path.exists(settings.TESSDATA_DIR) else None

    def preprocess_image(self, img_np: np.ndarray) -> np.ndarray:
        """
        Grayscale conversion, deskewing, noise removal, and contrast normalization (FR-7).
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
                
            if abs(angle) > 0.5 and abs(angle) < 45:
                (h, w) = thresh.shape[:2]
                center = (w // 2, h // 2)
                M = cv2.getRotationMatrix2D(center, angle, 1.0)
                rotated = cv2.warpAffine(contrast, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                return rotated
                
        return contrast

    def extract_text_from_file(self, file_path: str, lang: str = "eng+hin", original_filename: str = "") -> dict:
        """
        Extracts text from PDF or image using Tesseract 5.4 with bilingual support (FR-8, FR-9).
        Computes OCR confidence score.
        """
        ext = os.path.splitext(original_filename or file_path)[1].lower()
        extracted_pages = []
        confidences = []
        
        # 1. Plain text / Markdown / CSV files
        if ext in [".txt", ".csv", ".json", ".tsv", ".md"]:
            try:
                with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                return {
                    "text": content,
                    "confidence": 99.0,
                    "page_count": 1,
                    "is_flagged": False,
                    "qc_reason": None
                }
            except Exception as e:
                pass

        # 2. Word documents (.docx)
        if ext == ".docx":
            try:
                import docx
                doc = docx.Document(file_path)
                full_text = []
                for p in doc.paragraphs:
                    if p.text.strip():
                        full_text.append(p.text)
                for table in doc.tables:
                    for row in table.rows:
                        row_vals = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                        if row_vals:
                            full_text.append(" | ".join(row_vals))
                return {
                    "text": "\n".join(full_text),
                    "confidence": 98.0,
                    "page_count": 1,
                    "is_flagged": False,
                    "qc_reason": None
                }
            except Exception as e:
                pass

        # 3. Excel Spreadsheets (.xlsx, .xls)
        if ext in [".xlsx", ".xls"]:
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
                return {
                    "text": "\n".join(full_text),
                    "confidence": 98.0,
                    "page_count": len(wb.sheetnames),
                    "is_flagged": False,
                    "qc_reason": None
                }
            except Exception as e:
                pass

        tess_config = f'--tessdata-dir "{self.tessdata_dir}" --oem 1 --psm 3' if self.tessdata_dir else '--oem 1 --psm 3'
        
        images = []
        if ext == ".pdf":
            # Convert PDF pages to PIL images (falls back gracefully to PyPDF/fitz)
            try:
                images = convert_from_path(file_path, dpi=200)
            except Exception as e:
                try:
                    import pymupdf
                    doc = pymupdf.open(file_path)
                    full_text = "\n".join([page.get_text() for page in doc])
                    return {
                        "text": full_text,
                        "confidence": 94.0,
                        "page_count": len(doc),
                        "is_flagged": False,
                        "qc_reason": None
                    }
                except Exception:
                    import pypdf
                    reader = pypdf.PdfReader(file_path)
                    full_text = "\n".join([page.extract_text() or "" for page in reader.pages])
                    return {
                        "text": full_text,
                        "confidence": 92.0,
                        "page_count": len(reader.pages),
                        "is_flagged": False,
                        "qc_reason": None
                    }
        else:
            # Single image file (PNG, JPG, etc.)
            images = [Image.open(file_path)]

        for idx, pil_img in enumerate(images):
            np_img = np.array(pil_img)
            processed_img = self.preprocess_image(np_img)
            
            # OCR Data with confidence
            try:
                data = pytesseract.image_to_data(
                    processed_img,
                    lang=lang,
                    config=tess_config,
                    output_type=pytesseract.Output.DICT
                )
                page_text = pytesseract.image_to_string(processed_img, lang=lang, config=tess_config)
                
                # Calculate average word confidence
                valid_confs = [int(c) for c in data['conf'] if str(c).isdigit() and int(c) >= 0]
                avg_conf = float(np.mean(valid_confs)) if valid_confs else 85.0
            except Exception as e:
                page_text = pytesseract.image_to_string(processed_img, lang="eng")
                avg_conf = 80.0
                
            extracted_pages.append(page_text)
            confidences.append(avg_conf)

        overall_conf = float(np.mean(confidences)) if confidences else 0.0
        full_text = "\n\n--- Page Break ---\n\n".join(extracted_pages)
        
        # FR-9: flag low confidence extractions (< 75%)
        is_flagged = overall_conf < 75.0
        qc_reason = f"Low OCR confidence ({overall_conf:.1f}% < 75.0%)" if is_flagged else None
        
        return {
            "text": full_text,
            "confidence": round(overall_conf, 2),
            "page_count": len(images),
            "is_flagged": is_flagged,
            "qc_reason": qc_reason
        }
