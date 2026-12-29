"""Render the comprehensive Markdown comparison report to an A4 PDF."""

from __future__ import annotations

import html
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
REPORT_MD = REPO / "docs" / "archive" / "v2.1.1" / "ALL_COMPARISON_REPORT.md"
REPORT_PDF = REPO / "docs" / "archive" / "v2.1.1" / "ALL_COMPARISON_REPORT.pdf"


def find_browser():
    candidates = [
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path("/usr/bin/google-chrome"),
        Path("/usr/bin/chromium"),
        Path("/usr/bin/chromium-browser"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    for name in ("msedge", "google-chrome", "chromium", "chromium-browser"):
        resolved = shutil.which(name)
        if resolved:
            return Path(resolved)
    raise FileNotFoundError(
        "No Chromium-based browser found for PDF rendering."
    )


def main():
    source = REPORT_MD.read_text(encoding="utf-8")
    body = markdown.markdown(
        source,
        extensions=["tables", "fenced_code", "toc", "sane_lists"],
        extension_configs={
            "toc": {
                "permalink": False,
                "toc_depth": "2-3",
            }
        },
    )

    def resolve_image(match):
        alt, relative = match.group(1), match.group(2)
        resolved = (REPORT_MD.parent / relative).resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Missing report image: {resolved}")
        escaped_alt = html.escape(alt)
        return (
            f'<figure><img src="{resolved.as_uri()}" alt="{escaped_alt}" />'
            f"<figcaption>{escaped_alt}</figcaption></figure>"
        )

    body = re.sub(
        r'<p><img alt="([^"]*)" src="([^"]+)" /></p>',
        resolve_image,
        body,
    )

    css = """
    @page {
      size: A4;
      margin: 15mm 14mm 16mm 14mm;
    }
    * { box-sizing: border-box; }
    body {
      font-family: "Microsoft YaHei", "SimSun", "Noto Sans CJK SC", sans-serif;
      color: #17242e;
      font-size: 9.5pt;
      line-height: 1.55;
      margin: 0;
    }
    h1 {
      color: #173e59;
      font-size: 23pt;
      text-align: center;
      margin: 4mm 0 7mm;
      padding-bottom: 5mm;
      border-bottom: 2px solid #3e6a8a;
    }
    h2 {
      color: #173e59;
      font-size: 15pt;
      margin-top: 3mm;
      padding: 2mm 0 1.5mm;
      border-bottom: 1px solid #9eb4c4;
      break-before: page;
      break-after: avoid;
    }
    h1 + h2 {
      break-before: auto;
    }
    h3 {
      color: #2f5873;
      font-size: 11.5pt;
      margin-top: 5mm;
      break-after: avoid;
    }
    p { margin: 2.2mm 0; }
    ul, ol { margin: 2mm 0 2mm 6mm; padding-left: 4mm; }
    li { margin: 1mm 0; }
    blockquote {
      border-left: 3px solid #d49a3a;
      background: #fff8ea;
      margin: 3mm 0;
      padding: 2mm 3mm;
      color: #5b4a26;
    }
    code {
      font-family: "Cascadia Mono", "Consolas", monospace;
      background: #eef2f5;
      border-radius: 2px;
      padding: 0.3mm 1mm;
      font-size: 8.5pt;
    }
    pre {
      background: #17242e;
      color: #eff5f8;
      border-radius: 3px;
      padding: 3mm;
      white-space: pre-wrap;
      font-size: 8pt;
    }
    pre code { background: transparent; color: inherit; padding: 0; }
    table {
      border-collapse: collapse;
      width: 100%;
      margin: 3mm 0 4mm;
      font-size: 7.6pt;
      break-inside: avoid;
    }
    th, td {
      border: 1px solid #b7c3cc;
      padding: 1.4mm 1.6mm;
      vertical-align: top;
    }
    th { background: #e7eef3; color: #173e59; font-weight: 700; }
    tr:nth-child(even) td { background: #f8fafb; }
    figure {
      margin: 4mm 0 7mm;
      break-inside: avoid;
      text-align: center;
    }
    figure img {
      display: block;
      width: 100%;
      max-height: 205mm;
      object-fit: contain;
      border: 1px solid #d4dde3;
      background: white;
    }
    figcaption {
      color: #536572;
      font-size: 8pt;
      margin-top: 1.5mm;
    }
    a { color: #265f87; text-decoration: none; }
    """
    document = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <title>全量对比实验综合报告</title>
  <style>{css}</style>
</head>
<body>{body}</body>
</html>"""

    browser = find_browser()
    with tempfile.TemporaryDirectory(prefix="comparison_report_") as temporary:
        html_path = Path(temporary) / "report.html"
        html_path.write_text(document, encoding="utf-8")
        command = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            f"--print-to-pdf={REPORT_PDF}",
            html_path.as_uri(),
        ]
        completed = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=120,
            check=False,
        )
        if completed.returncode != 0 or not REPORT_PDF.exists():
            output = completed.stdout.decode("utf-8", errors="replace")[-4000:]
            raise RuntimeError(
                f"PDF rendering failed with code {completed.returncode}: {output}"
            )
    if REPORT_PDF.stat().st_size < 100_000:
        raise RuntimeError("Generated PDF is unexpectedly small")
    print(
        os.fspath(REPORT_PDF),
        REPORT_PDF.stat().st_size,
    )


if __name__ == "__main__":
    main()
