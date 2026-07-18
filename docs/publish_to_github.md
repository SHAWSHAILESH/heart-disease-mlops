# Publishing to your personal GitHub account

You told me to keep everything off Intuit infrastructure, so **create a
fresh personal repo** and only then wire this project's local git to it.

## 1. Create the repo (browser, ~30 s)

1. Open `https://github.com/new` while signed in with your **personal**
   account (not the Intuit SSO one).
2. Repository name: `heart-disease-mlops` (or anything you prefer).
3. Visibility: **Public** works best for the assignment because the graders
   need to browse it.
4. Do **NOT** initialise with README, .gitignore or licence — this project
   already ships one of each.
5. Click "Create repository". Copy the SSH URL, e.g.
   `git@github.com:<your-user>/heart-disease-mlops.git`.

## 2. Initialise git locally

```bash
cd ~/college-mlops-assignment
git init -b main
git add .
git status                   # sanity-check — nothing under .venv/, mlruns/, data/raw/
git commit -m "Initial commit: end-to-end MLOps for UCI Heart Disease"
```

If any leaked file shows up in `git status` that should not be committed
(e.g. an IDE profile, a credentials file), add it to `.gitignore` and
`git rm --cached <file>` before pushing.

## 3. Wire the remote and push

```bash
git remote add origin git@github.com:<your-user>/heart-disease-mlops.git
git push -u origin main
```

If you use HTTPS instead of SSH:

```bash
git remote add origin https://github.com/<your-user>/heart-disease-mlops.git
git push -u origin main         # will prompt for a Personal Access Token
```

Personal Access Token (classic) needs the `repo` scope. Generate at
`https://github.com/settings/tokens`.

## 4. First CI run

As soon as the push completes, open the **Actions** tab of the repository
in the browser. You will see the CI workflow triggered automatically. Wait
for it to go fully green, then screenshot it for the report (see
`screenshots/README.md`).

If the first run is red, click into the failing job — the log will point at
the cause (usually a missing dataset step or a network hiccup, easy to
re-run).

## 5. Update the report

Once the repo URL is stable, open `docs/report.md` and replace the
placeholder near the top:

```
**Repository:** _(to be inserted after publishing to GitHub)_
```

with the real URL, then commit + push:

```bash
git add docs/report.md
git commit -m "docs: add repository URL"
git push
```

Done. The submission bundle is now: the GitHub URL, the PDF export of
`docs/report.md` (see `docs/export_report_to_pdf.md`), and the video.
