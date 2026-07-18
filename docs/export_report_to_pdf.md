# Exporting `report.md` to PDF

The assignment asks for a **10-page doc/docx/pdf**. `docs/report.md` is
already well under that. Two easy ways to produce the PDF:

## Option A — VS Code / Cursor markdown preview

1. Open `docs/report.md` in your editor.
2. Right-click → "Open Preview" (Cmd-Shift-V).
3. In the preview, right-click → "Save as PDF" (or use the "Markdown PDF"
   extension by yzane if you don't have it built in).
4. Save as `docs/report.pdf`.

## Option B — Pandoc (needs a LaTeX distribution)

```bash
brew install pandoc
brew install --cask basictex          # ~100 MB; skip if you already have MacTeX
eval "$(/usr/libexec/path_helper)"    # picks up the new pdflatex on PATH

cd ~/college-mlops-assignment
pandoc docs/report.md \
    -o docs/report.pdf \
    --pdf-engine=pdflatex \
    --resource-path=.:docs \
    -V geometry:margin=1in
```

## Option C — Print-to-PDF from the browser

1. Push to GitHub first.
2. Open `https://github.com/<you>/heart-disease-mlops/blob/main/docs/report.md`
   in Chrome. GitHub renders the markdown natively.
3. File → Print → "Save as PDF" destination. Set scale to ~90% so the
   architecture image stays on one page.
