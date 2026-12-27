"""Print paper.html to paper.pdf with a headless Chromium browser.

    python experiments/build_pdf.py

build_site.py calls this after it writes paper.html, so normally you do not run it
by hand. It needs Microsoft Edge or Google Chrome. Set the BROWSER environment variable
to use a browser installed somewhere else.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT  # GitHub Pages serves this repository from its root
PAPER_DOI = json.loads((ROOT / "project.json").read_text(encoding="utf-8")).get("paperDoi", "")

# Written into the PDF's document properties, which indexers such as Google
# Scholar read alongside the first page.
METADATA = {
    "/Title": "Counting words, forecasting trends: a known-truth evaluation of automatic ARIMA forecasts for "
              "topic counts in dated text",
    "/Author": "Victor Odhiambo Adero",
    "/Subject": "Working paper, 27 December 2026" + (f". DOI {PAPER_DOI}" if PAPER_DOI else ""),
    "/Keywords": "forecast evaluation; count time series; prediction intervals; calibration; ARIMA; "
                 "rolling-origin backtest; topic monitoring; text analytics; Poisson-binomial distribution; "
                 "simulation study",
}
if PAPER_DOI:
    METADATA["/DOI"] = PAPER_DOI

CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
]
NAMES = ["msedge", "microsoft-edge", "google-chrome", "chromium", "chromium-browser", "chrome"]


def find_browser() -> str | None:
    if os.environ.get("BROWSER") and Path(os.environ["BROWSER"]).exists():
        return os.environ["BROWSER"]
    for path in sorted(CANDIDATES, key=lambda p: "Chrome" not in p):
        if Path(path).exists():
            return path
    for name in NAMES:
        found = shutil.which(name)
        if found:
            return found
    return None


def print_pdf(html_path: Path = DOCS / "paper.html", pdf_path: Path = DOCS / "paper.pdf") -> Path:
    browser = find_browser()
    if browser is None:
        raise RuntimeError("no Edge or Chrome found; set BROWSER to a Chromium-based browser")
    # Keep the previous edition intact until a complete new PDF is ready.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        target = Path(profile) / "draft.pdf"
        proc = subprocess.Popen(
            [
                browser,
                "--headless=new",
                "--disable-gpu",
                "--disable-background-networking",
                "--disable-extensions",
                "--no-default-browser-check",
                "--no-first-run",
                f"--user-data-dir={profile}",
                "--no-pdf-header-footer",
                "--run-all-compositor-stages-before-draw",
                "--virtual-time-budget=10000",  # time for images to load
                f"--print-to-pdf={target}",
                html_path.resolve().as_uri(),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        # Some Windows Chromium builds keep the temporary profile open after
        # printing. Check the end marker and a stable length before exiting.
        deadline = time.monotonic() + 180
        size = 0
        try:
            while time.monotonic() < deadline:
                try:
                    with target.open("rb") as fh:
                        length = fh.seek(0, os.SEEK_END)
                        if length == size and length > 20_000:
                            fh.seek(-128, os.SEEK_END)
                            if fh.read().rstrip().endswith(b"%%EOF"):
                                break
                        size = length
                except (FileNotFoundError, PermissionError):
                    pass
                if proc.poll() not in (None, 0):
                    raise RuntimeError(f"Browser exited with code {proc.returncode}")
                time.sleep(.5)
            else:
                raise RuntimeError("The browser did not finish writing the PDF in three minutes")
        finally:
            try:
                proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                # This handle belongs only to the isolated headless exporter.
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    # On Windows shutdown can lag after the finished file is closed.
                    print("The PDF is complete. Chromium is still exiting.", file=sys.stderr)
        set_metadata(target)
        staged = pdf_path.with_suffix(".pdf.tmp")
        shutil.copyfile(target, staged)
        staged.replace(pdf_path)
    return pdf_path


def set_metadata(pdf_path: Path) -> None:
    """Replace the browser's page-title metadata with the paper's own."""
    try:
        import logging

        from pypdf import PdfReader, PdfWriter

        logging.getLogger("pypdf").setLevel(logging.ERROR)  # Skia's trailer size warning
    except ImportError:
        print("note: pypdf not installed, so the PDF keeps the browser's metadata", file=sys.stderr)
        return
    reader = PdfReader(pdf_path)
    # A relative link printed from a local file becomes a file:/// address on this machine:
    # useless to readers and a leak of the local folder. Every link in the PDF must be absolute.
    local = sorted({str(annot.get_object().get("/A", {}).get("/URI", ""))
                    for page in reader.pages for annot in page.get("/Annots") or []
                    if str(annot.get_object().get("/A", {}).get("/URI", "")).startswith("file:")})
    if local:
        raise RuntimeError(f"the PDF links to local files: {local}; make those links absolute "
                           "or hide them in print")
    writer = PdfWriter(clone_from=reader)
    writer.add_metadata(METADATA)
    with open(pdf_path, "wb") as fh:
        writer.write(fh)


if __name__ == "__main__":
    try:
        out = print_pdf()
    except (RuntimeError, subprocess.SubprocessError) as err:
        sys.exit(f"PDF not built: {err}")
    print("PDF written to", out)
