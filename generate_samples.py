import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib import colors

def generate_sample_reports():
    samples_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "sample_reports"))
    os.makedirs(samples_dir, exist_ok=True)
    
    # 1. Critical Emergency Report (Severe Hyperkalemia & Acute Renal Failure)
    pdf_path_1 = os.path.join(samples_dir, "critical_renal_report.pdf")
    c1 = canvas.Canvas(pdf_path_1, pagesize=letter)
    
    # Header
    c1.setFont("Helvetica-Bold", 16)
    c1.drawString(50, 750, "GOVERNMENT CENTRAL HOSPITAL & DIAGNOSTIC LAB")
    c1.setFont("Helvetica", 10)
    c1.drawString(50, 735, "Dept of Pathology & Biochemistry | ABHA Enabled Health Facility")
    c1.line(50, 725, 550, 725)
    
    # Patient Info (Includes Hindi labels common in Indian govt hospitals)
    c1.setFont("Helvetica-Bold", 10)
    c1.drawString(50, 705, "Patient Name / मरीज का नाम: Ramesh Kumar Sharma")
    c1.drawString(350, 705, "Age / लिंग: 58 Yrs / Male")
    c1.drawString(50, 688, "ABHA ID: 91-2345-6789-0123@abdm")
    c1.drawString(350, 688, "MRN: MRN-SKIT-2026-9011")
    c1.drawString(50, 671, "Ref By: Dr. Hari Mohan Bhati")
    c1.drawString(350, 671, "Sample Date: 18-Nov-2026 09:30 AM")
    c1.line(50, 660, 550, 660)
    
    # Test Results Table
    c1.setFont("Helvetica-Bold", 11)
    c1.drawString(50, 640, "INVESTIGATION")
    c1.drawString(240, 640, "RESULT")
    c1.drawString(330, 640, "UNIT")
    c1.drawString(420, 640, "REFERENCE RANGE")
    c1.line(50, 632, 550, 632)
    
    c1.setFont("Helvetica", 10)
    rows_1 = [
        ("Serum Potassium (K+)", "6.8", "mEq/L", "3.5 - 5.1"),
        ("Serum Creatinine", "4.6", "mg/dL", "0.6 - 1.2"),
        ("Blood Urea Nitrogen", "84.0", "mg/dL", "7.0 - 20.0"),
        ("Hemoglobin (Hb)", "8.2", "g/dL", "12.0 - 17.5"),
        ("WBC Count (TLC)", "12500", "cells/mcL", "4000 - 11000"),
        ("Platelet Count", "180000", "cells/mcL", "150000 - 450000"),
        ("Fasting Blood Sugar", "188", "mg/dL", "70 - 99"),
        ("Total Cholesterol", "240", "mg/dL", "125 - 200"),
    ]
    
    y = 612
    for item, res, unit, ref in rows_1:
        c1.drawString(50, y, item)
        c1.drawString(240, y, res)
        c1.drawString(330, y, unit)
        c1.drawString(420, y, ref)
        y -= 22
        
    c1.line(50, y + 10, 550, y + 10)
    c1.setFont("Helvetica-Bold", 9)
    c1.drawString(50, y - 10, "CLINICAL REMARKS & PANIC ALERTS:")
    c1.setFont("Helvetica", 8.5)
    c1.drawString(50, y - 26, "Potassium critically elevated (6.8 mEq/L) - Acute cardiac arrest risk. Notify attending physician immediately.")
    c1.drawString(50, y - 40, "Serum Creatinine 4.6 mg/dL reflects acute renal insufficiency / CKD stage IV-V.")
    c1.drawString(50, y - 60, "*** Electronic signature verified by Automated Lab Gateway ***")
    c1.save()
    print("Generated:", pdf_path_1)

    # 2. Diabetic Profile Report
    pdf_path_2 = os.path.join(samples_dir, "diabetic_lipid_report.pdf")
    c2 = canvas.Canvas(pdf_path_2, pagesize=letter)
    c2.setFont("Helvetica-Bold", 16)
    c2.drawString(50, 750, "SMS MEDICAL COLLEGE & ASSOCIATED HOSPITALS")
    c2.setFont("Helvetica", 10)
    c2.drawString(50, 735, "Department of Clinical Pathology & Endocrinology")
    c2.line(50, 725, 550, 725)
    
    c2.setFont("Helvetica-Bold", 10)
    c2.drawString(50, 705, "Patient Name / रोगी का नाम: Sunita Verma")
    c2.drawString(350, 705, "Age / लिंग: 48 Yrs / Female")
    c2.drawString(50, 688, "ABHA ID: 91-4567-8901-2345@abdm")
    c2.drawString(350, 688, "MRN: MRN-SKIT-2026-8042")
    c2.drawString(50, 671, "Ref By: Dr. Hari Mohan Bhati")
    c2.drawString(350, 671, "Sample Date: 17-Nov-2026 08:15 AM")
    c2.line(50, 660, 550, 660)
    
    c2.setFont("Helvetica-Bold", 11)
    c2.drawString(50, 640, "INVESTIGATION")
    c2.drawString(240, 640, "RESULT")
    c2.drawString(330, 640, "UNIT")
    c2.drawString(420, 640, "REFERENCE RANGE")
    c2.line(50, 632, 550, 632)
    
    c2.setFont("Helvetica", 10)
    rows_2 = [
        ("HbA1c", "9.4", "%", "4.0 - 5.7"),
        ("Fasting Blood Sugar", "195", "mg/dL", "70 - 99"),
        ("Post Prandial Glucose", "280", "mg/dL", "90 - 140"),
        ("Total Cholesterol", "255", "mg/dL", "125 - 200"),
        ("LDL Cholesterol", "165", "mg/dL", "50 - 100"),
        ("HDL Cholesterol", "36", "mg/dL", "40 - 60"),
        ("Serum Creatinine", "0.95", "mg/dL", "0.6 - 1.2"),
        ("Hemoglobin", "13.2", "g/dL", "12.0 - 17.5"),
    ]
    
    y = 612
    for item, res, unit, ref in rows_2:
        c2.drawString(50, y, item)
        c2.drawString(240, y, res)
        c2.drawString(330, y, unit)
        c2.drawString(420, y, ref)
        y -= 22
        
    c2.line(50, y + 10, 550, y + 10)
    c2.setFont("Helvetica-Bold", 9)
    c2.drawString(50, y - 10, "CLINICAL INTERPRETATION:")
    c2.setFont("Helvetica", 8.5)
    c2.drawString(50, y - 26, "Severe uncontrolled hyperglycemia and dyslipidemia. Suspected Type 2 Diabetes Mellitus.")
    c2.drawString(50, y - 40, "Prescription review: Consider Metformin and Atorvastatin adjustment.")
    c2.drawString(50, y - 60, "*** System Certified Report ***")
    c2.save()
    print("Generated:", pdf_path_2)

if __name__ == "__main__":
    generate_sample_reports()
