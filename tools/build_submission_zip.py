"""Build a submission-ready ZIP of the project for the college portal.

Bundles everything a grader needs to reproduce the work end-to-end, minus
the huge / regenerable stuff:

Included:
    - all source (src/, tests/, deploy/, tools/, notebooks/, data/)
    - Dockerfile, docker-compose.yml, requirements*.txt, .github/, pyproject
    - the pre-trained model (models/heart_disease_pipeline.joblib) so the
      grader can run the API without re-training
    - the raw dataset (data/raw/) so the grader doesn't need internet
    - screenshots/, docs/report.pdf, docs/walkthrough.{mp4,srt,webm}, README.md
    - .git/ history (so provenance is visible if opened as a git repo)

Excluded:
    - .venv/                    (~1 GB, always regenerable)
    - mlruns/, mlflow.db        (2 MB, regenerable and grader-unfriendly)
    - docs/video_frames/        (build artefacts of the video)
    - __pycache__/, .pytest_cache/, .ruff_cache/, .DS_Store
    - kubectl config bleed, .env files, editor cruft

Output:
    ~/college-mlops-assignment-submission.zip
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Directories to skip entirely
EXCLUDE_DIRS = {
    ".venv",
    "venv",
    "env",
    "mlruns",
    "mlartifacts",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".ipynb_checkpoints",
    "htmlcov",
    ".mypy_cache",
    "docs/video_frames",     # relative-path match, see is_excluded_dir
}

# Filename globs to skip
EXCLUDE_FILES = [
    "*.pyc",
    "*.pyo",
    ".DS_Store",
    ".env",
    ".env.*",
    "mlflow.db",
    "*.log",
]


def is_excluded_dir(rel_dir: Path) -> bool:
    """Return True if this directory (or any parent below the project root)
    should be excluded from the ZIP.
    """
    parts = rel_dir.parts
    for name in parts:
        if name in EXCLUDE_DIRS:
            return True
    # allow multi-segment exclusions like docs/video_frames
    rel = rel_dir.as_posix()
    for pat in EXCLUDE_DIRS:
        if "/" in pat and (rel == pat or rel.startswith(pat + "/")):
            return True
    return False


def is_excluded_file(name: str) -> bool:
    return any(fnmatch.fnmatch(name, pat) for pat in EXCLUDE_FILES)


def build(root: Path, out_path: Path, include_git: bool) -> tuple[int, int]:
    """Return (file_count, uncompressed_bytes)."""
    if not include_git:
        EXCLUDE_DIRS.add(".git")

    file_count = 0
    total_bytes = 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()

    # Prefix inside the ZIP so unzipping produces one clean folder
    top = out_path.stem  # e.g. heart-disease-mlops-submission

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED,
                          compresslevel=6) as zf:
        for dirpath, dirnames, filenames in os.walk(root):
            rel_dir = Path(dirpath).relative_to(root)
            # Prune walk: mutate dirnames in place so os.walk skips excluded subtrees
            dirnames[:] = [
                d for d in dirnames
                if not is_excluded_dir(rel_dir / d)
            ]
            if is_excluded_dir(rel_dir):
                continue

            for fname in filenames:
                if is_excluded_file(fname):
                    continue
                fpath = Path(dirpath) / fname
                if not fpath.is_file():
                    continue
                # arcname = <top>/<relative path>
                arcname = Path(top) / rel_dir / fname
                zf.write(fpath, arcname.as_posix())
                file_count += 1
                total_bytes += fpath.stat().st_size

    return file_count, total_bytes


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out",
        default=str(Path.home() / "heart-disease-mlops-submission.zip"),
        help="Path of the ZIP to write.",
    )
    ap.add_argument(
        "--no-git",
        action="store_true",
        help="Exclude the .git/ directory (smaller, but loses history).",
    )
    ap.add_argument(
        "--slim",
        action="store_true",
        help="Portal-friendly build: drops .git AND docs/walkthrough.webm "
             "(mp4 is kept as the primary video).  Keeps the ZIP <10 MB "
             "for portals like BITS Taxila that cap attachments at 10 MB.",
    )
    args = ap.parse_args(argv)

    if args.slim:
        args.no_git = True
        EXCLUDE_FILES.append("walkthrough.webm")

    out_path = Path(args.out).expanduser().resolve()
    print(f"[zip] project root : {PROJECT_ROOT}")
    print(f"[zip] output       : {out_path}")
    print(f"[zip] include .git : {'no' if args.no_git else 'yes'}")

    n_files, n_bytes = build(PROJECT_ROOT, out_path, include_git=not args.no_git)

    zip_size = out_path.stat().st_size
    print(
        f"[zip] {n_files:,} files, "
        f"{n_bytes/1024/1024:,.1f} MB uncompressed, "
        f"{zip_size/1024/1024:,.1f} MB compressed"
    )
    print(f"[done] {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
