"""HTML -> PDF con Edge sin interfaz. Uso: python scripts/html_a_pdf.py informes/informe_examen2.html informes/informe_examen2.pdf"""
import subprocess
import sys
import tempfile
from pathlib import Path

EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
src, dst = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
with tempfile.TemporaryDirectory() as prof:
    r = subprocess.run([EDGE, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={prof}",
                        f"--print-to-pdf={dst}", src.as_uri()], capture_output=True, text=True, timeout=180)
print(r.returncode, dst.exists() and dst.stat().st_size)
