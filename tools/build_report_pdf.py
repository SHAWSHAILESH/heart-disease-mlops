"""Convert docs/report.md to docs/report.pdf.

Pipeline:
    report.md  --pandoc-->  report.html  --weasyprint-->  report.pdf

Design:
    - pandoc (GFM -> HTML5, `--embed-resources`) inlines the architecture PNG
      and any other referenced assets, so the intermediate HTML is fully
      self-contained.  We deliberately do NOT use pandoc's own PDF backend
      because that requires a LaTeX engine which is not installed.
    - WeasyPrint renders the HTML into a print-quality A4 PDF using the
      inline stylesheet defined below.  No browser involvement, so this
      runs the same headless / on CI as it does on the laptop.

Invocation:
    python tools/build_report_pdf.py                          # default paths
    python tools/build_report_pdf.py --md docs/report.md --pdf docs/report.pdf
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from textwrap import dedent

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# GitHub-ish print stylesheet.  Everything inline so this file has no external
# fetches at render time.
CSS = dedent("""
    @page { size: A4; margin: 18mm 15mm 20mm 15mm; }
    html, body { background: #ffffff; }
    body {
        font-family: -apple-system, "SF Pro Text", "Segoe UI", Helvetica,
                     Arial, sans-serif;
        font-size: 10.5pt;
        line-height: 1.55;
        color: #1f2328;
        margin: 0;
        padding: 0;
    }
    h1 {
        font-size: 20pt;
        border-bottom: 1px solid #d0d7de;
        padding-bottom: 6px;
        margin-top: 0;
    }
    h2 {
        font-size: 15pt;
        border-bottom: 1px solid #d0d7de;
        padding-bottom: 4px;
        margin-top: 22pt;
    }
    h3 { font-size: 12.5pt; margin-top: 16pt; }
    h4 { font-size: 11pt; }
    p, li { orphans: 3; widows: 3; }
    code {
        font-family: "SF Mono", Menlo, Consolas, monospace;
        font-size: 9.5pt;
        background: #f6f8fa;
        padding: 1px 4px;
        border-radius: 4px;
    }
    pre {
        background: #f6f8fa;
        padding: 10px 12px;
        border-radius: 6px;
        overflow-x: auto;
        page-break-inside: avoid;
        white-space: pre-wrap;
        word-break: break-word;
    }
    pre code { background: transparent; padding: 0; font-size: 9pt; }
    table {
        border-collapse: collapse;
        width: 100%;
        margin: 8pt 0;
        font-size: 10pt;
        page-break-inside: avoid;
    }
    th, td {
        border: 1px solid #d0d7de;
        padding: 5px 8px;
        text-align: left;
        vertical-align: top;
    }
    th { background: #f6f8fa; }
    img { max-width: 100%; height: auto; page-break-inside: avoid; }
    a { color: #0969da; text-decoration: none; }
    blockquote {
        border-left: 3px solid #d0d7de;
        color: #57606a;
        padding: 4px 12px;
        margin: 6pt 0;
    }
    hr { border: none; border-top: 1px solid #d0d7de; margin: 16pt 0; }
""").strip()


def render_html(md_path: Path, html_path: Path) -> None:
    """Turn markdown into a self-contained HTML file.

    `--embed-resources` base64-encodes referenced images into the HTML, so
    downstream tooling doesn't need to worry about relative paths.
    """
    css_file = html_path.parent / "report.css"
    css_file.write_text(CSS)

    cmd = [
        "pandoc",
        str(md_path),
        "--from=gfm",
        "--to=html5",
        "--standalone",
        "--embed-resources",
        f"--resource-path={md_path.parent}",
        f"--css={css_file.name}",
        "--metadata=title:Heart Disease MLOps — Assignment Report",
        "-o", str(html_path),
    ]
    print("[pandoc] " + " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=html_path.parent)


def render_pdf(html_path: Path, pdf_path: Path) -> None:
    """Render the HTML to PDF with WeasyPrint."""
    import weasyprint  # imported lazily so `--help` works without the lib

    print(f"[weasyprint] {html_path} -> {pdf_path}")
    weasyprint.HTML(filename=str(html_path)).write_pdf(str(pdf_path))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default="docs/report.md")
    ap.add_argument("--pdf", default="docs/report.pdf")
    args = ap.parse_args(argv)

    md_path = (PROJECT_ROOT / args.md).resolve()
    pdf_path = (PROJECT_ROOT / args.pdf).resolve()
    if not md_path.exists():
        print(f"ERROR: {md_path} not found", file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory(prefix="report-html-") as td:
        html_dir = Path(td)
        # Symlink docs/ siblings so pandoc can find architecture.png etc.
        for sibling in md_path.parent.iterdir():
            if sibling.name == md_path.name:
                continue
            (html_dir / sibling.name).symlink_to(sibling)
        shutil.copy2(md_path, html_dir / md_path.name)

        html_path = html_dir / "report.html"
        render_html(html_dir / md_path.name, html_path)
        render_pdf(html_path, pdf_path)

    size_kb = pdf_path.stat().st_size / 1024
    print(f"[done] {pdf_path}  ({size_kb:,.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
