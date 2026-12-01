"""
Reusable PPTX and PDF Presentation Automation Template
======================================================
Template script for the academic-presentation-expert skill.
"""

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE
import os
import subprocess

def create_presentation_base():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    return prs

def export_to_pdf(pptx_path, pdf_path=None):
    if not pdf_path:
        pdf_path = os.path.splitext(pptx_path)[0] + ".pdf"
    
    ps_cmd = f"""
    $ppt = New-Object -ComObject PowerPoint.Application
    $pres = $ppt.Presentations.Open('{os.path.abspath(pptx_path)}', [Microsoft.Office.Core.MsoTriState]::msoTrue, [Microsoft.Office.Core.MsoTriState]::msoFalse, [Microsoft.Office.Core.MsoTriState]::msoFalse)
    $pres.SaveAs('{os.path.abspath(pdf_path)}', 32)
    $pres.Close()
    $ppt.Quit()
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($ppt) | Out-Null
    """
    cmd = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_cmd]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode == 0:
        print(f"Exported PDF to: {pdf_path}")
        return True
    else:
        print(f"Failed to export PDF: {res.stderr}")
        return False

