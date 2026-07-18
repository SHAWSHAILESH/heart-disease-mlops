"""Build a subtitled walk-through video (no voice) from the project's
screenshots.

Design:
* Every scene is one 1920x1080 PNG frame composed by Pillow.
* Composition:
    - dark navy background
    - a bold "chapter" label in the top-left
    - the source screenshot letter-boxed into a centred content area
    - a subtitle band across the bottom with 1-2 lines of readable text
* ffmpeg concatenates the PNGs into an H.264 MP4 with a per-scene duration.
* All work is deterministic — re-run to regenerate.

Invocation:
    python tools/build_walkthrough_video.py \
        --out docs/walkthrough.mp4 --fps 30

The generated video sits at docs/walkthrough.mp4 and lasts ~90-110s.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import textwrap
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Layout constants
# ---------------------------------------------------------------------------
W, H = 1920, 1080
BG = (18, 24, 38)           # deep navy
CARD_BG = (28, 34, 48)
ACCENT = (109, 199, 245)    # muted blue
CHAPTER_COLOR = (255, 199, 108)
SUB_BG = (10, 14, 24)
SUB_FG = (240, 240, 246)
FOOTER_COLOR = (140, 145, 160)

CONTENT_TOP = 130
CONTENT_BOTTOM = 830        # everything below this is the subtitle band
CONTENT_LEFT = 80
CONTENT_RIGHT = W - 80

FONT_CANDIDATES_BOLD = [
    "/System/Library/Fonts/SFNSRounded.ttf",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/Helvetica.ttc",
]
FONT_CANDIDATES_REG = [
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Menlo.ttc",
]


def load_font(paths: list[str], size: int) -> ImageFont.FreeTypeFont:
    for p in paths:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                continue
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Scene definition
# ---------------------------------------------------------------------------
@dataclass
class Scene:
    """One frame in the video."""

    chapter: str                # top-left label, e.g. "1 / 20 — EDA"
    title: str                  # short bold heading in the content area
    subtitle: str               # 1-2 lines shown in the bottom band
    image: str | None = None    # path to a screenshot (relative to project root)
    seconds: float = 5.0        # how long this scene stays on screen


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def scenes() -> list[Scene]:
    """Ordered list of scenes in the video."""
    return [
        Scene(
            chapter="Intro",
            title="Heart Disease Risk — End-to-End MLOps",
            subtitle="AIMLCZG523 Assignment 01  •  Shailesh Shaw  •  github.com/SHAWSHAILESH/heart-disease-mlops",
            image=None,
            seconds=5.0,
        ),
        Scene(
            chapter="0  Architecture",
            title="One pipeline, train → serve → monitor",
            subtitle="sklearn Pipeline is the contract shared by training and serving — no train/serve skew.",
            image="docs/architecture.png",
            seconds=8.0,
        ),
        Scene(
            chapter="1  Data + EDA",
            title="UCI Heart Disease (Cleveland) — 303 patients × 13 features",
            subtitle="Downloaded via data/download.sh.  Missing values only in `ca` and `thal` → median imputation.  Target binarised (severity ≥ 1 → 1).",
            image="models/plots/cm_logistic_regression.png",
            seconds=6.0,
        ),
        Scene(
            chapter="2  Experiments",
            title="MLflow experiment tracking",
            subtitle="Two runs — logistic_regression and random_forest — with params, CV + test metrics, ROC + confusion-matrix plots, and the fitted sklearn model.",
            image="screenshots/mlflow_experiments.png",
            seconds=7.0,
        ),
        Scene(
            chapter="2  Experiments",
            title="Winner: Logistic Regression  •  CV ROC-AUC 0.907  •  test ROC-AUC 0.959",
            subtitle="Best params: C=1.0, penalty=l1.  All 15 metrics (CV + test) and full model logged to MLflow.",
            image="screenshots/mlflow_run_detail.png",
            seconds=7.0,
        ),
        Scene(
            chapter="3  Serving",
            title="FastAPI  •  POST /predict, GET /health, GET /model, GET /metrics",
            subtitle="Auto-generated Swagger UI at /docs.  Validates input with Pydantic before hitting the model.",
            image="screenshots/swagger_docs.png",
            seconds=7.0,
        ),
        Scene(
            chapter="3  Serving",
            title="Prediction returns label + confidence + probability",
            subtitle="Same sklearn pipeline that trained the model handles preprocessing at inference time.",
            image="screenshots/curl_predict.png",
            seconds=5.0,
        ),
        Scene(
            chapter="4  Docker",
            title="Two-stage Dockerfile on python:3.12-slim",
            subtitle="Wheels built once, runtime image trimmed.  Runs as unprivileged UID 10001 with a Docker HEALTHCHECK.",
            image="screenshots/docker_build.png",
            seconds=5.0,
        ),
        Scene(
            chapter="4  Docker",
            title="docker compose brings up API + Prometheus + Grafana",
            subtitle="Container reports (healthy) once /health passes the built-in probe.",
            image="screenshots/docker_run_healthy.png",
            seconds=5.0,
        ),
        Scene(
            chapter="5  Kubernetes",
            title="Deployed to local Rancher Desktop k3s",
            subtitle="2 replicas, rolling update, readiness + liveness on /health.  ClusterIP + LoadBalancer + Traefik Ingress.",
            image="screenshots/kubectl_get_pods.png",
            seconds=7.0,
        ),
        Scene(
            chapter="5  Kubernetes",
            title="Structured request-id logs, greppable via kubectl logs",
            subtitle="Every request tagged with a UUID via FastAPI middleware and mirrored back in the response header.",
            image="screenshots/kubectl_logs.png",
            seconds=6.0,
        ),
        Scene(
            chapter="5  Kubernetes",
            title="Reachable via LoadBalancer at 127.0.0.1:8080",
            subtitle="Klipper LB on Rancher/k3s binds the service on localhost — no port-forward needed.",
            image="screenshots/curl_via_lb.png",
            seconds=5.0,
        ),
        Scene(
            chapter="6  Monitoring",
            title="Prometheus scrapes the API",
            subtitle="Default HTTP metrics + custom counters:  hd_predictions_total{label}  and  hd_prediction_latency_seconds.",
            image="screenshots/prometheus_targets.png",
            seconds=6.0,
        ),
        Scene(
            chapter="6  Monitoring",
            title="Grafana dashboard, auto-provisioned",
            subtitle="Total predictions, disease vs no_disease split, p95 latency, HTTP errors, and per-label throughput time series.",
            image="screenshots/grafana_dashboard.png",
            seconds=8.0,
        ),
        Scene(
            chapter="7  CI/CD",
            title="GitHub Actions — lint · pytest · train · docker build · kubeconform",
            subtitle="Full pipeline runs on every push.  Model artefact, coverage report and docker-buildx cache are uploaded on every run.",
            image="screenshots/gha_run.png",
            seconds=7.0,
        ),
        Scene(
            chapter="7  CI/CD",
            title="Both jobs green in ~3 minutes",
            subtitle="Kubernetes manifests statically validated with kubeconform.  Pipeline fails fast on any lint / test / build error.",
            image="screenshots/gha_job_details.png",
            seconds=7.0,
        ),
        Scene(
            chapter="Wrap-up",
            title="Reproducible from README.md, top to bottom",
            subtitle="python -m src.train  |  docker build  |  kubectl apply -k deploy/k8s  |  open the Grafana dashboard.   Thanks for watching!",
            image=None,
            seconds=6.0,
        ),
    ]


# ---------------------------------------------------------------------------
# Frame rendering
# ---------------------------------------------------------------------------
def paste_letterboxed(base: Image.Image, image_path: Path,
                       box: tuple[int, int, int, int]) -> None:
    """Fit `image_path` inside `box` (left, top, right, bottom) keeping aspect."""
    x0, y0, x1, y1 = box
    box_w, box_h = x1 - x0, y1 - y0

    # Card behind the image
    card = Image.new("RGB", (box_w, box_h), CARD_BG)
    ImageDraw.Draw(card).rectangle([0, 0, box_w - 1, box_h - 1], outline=(60, 70, 90), width=2)
    base.paste(card, (x0, y0))

    if not image_path.is_file():
        return

    img = Image.open(image_path).convert("RGB")
    iw, ih = img.size
    scale = min((box_w - 40) / iw, (box_h - 40) / ih)
    new_w, new_h = int(iw * scale), int(ih * scale)
    img_r = img.resize((new_w, new_h), Image.LANCZOS)

    px = x0 + (box_w - new_w) // 2
    py = y0 + (box_h - new_h) // 2
    base.paste(img_r, (px, py))


def wrap(text: str, font: ImageFont.FreeTypeFont, max_width: int,
          draw: ImageDraw.ImageDraw) -> list[str]:
    """Break `text` into lines that fit `max_width` when rendered with `font`."""
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        trial = f"{cur} {w}".strip()
        left, top, right, bottom = draw.textbbox((0, 0), trial, font=font)
        if right - left <= max_width:
            cur = trial
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def render_scene(scene: Scene, index: int, out: Path) -> None:
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    f_chapter = load_font(FONT_CANDIDATES_BOLD, 30)
    f_title = load_font(FONT_CANDIDATES_BOLD, 44)
    f_footer = load_font(FONT_CANDIDATES_REG, 22)
    f_sub = load_font(FONT_CANDIDATES_REG, 30)

    # Top strip: chapter left, project name right
    draw.rectangle([0, 0, W, 80], fill=CARD_BG)
    draw.text((80, 22), scene.chapter, font=f_chapter, fill=CHAPTER_COLOR)
    project = "Heart Disease MLOps  •  Shailesh Shaw"
    right, _ = draw.textbbox((0, 0), project, font=f_footer)[2:]
    draw.text((W - right - 80, 30), project, font=f_footer, fill=FOOTER_COLOR)
    draw.rectangle([0, 80, W, 82], fill=ACCENT)

    # Title (large hero style for scenes with no image, standard otherwise)
    if scene.image is None:
        # Hero layout: title big and centred in the content area
        f_hero = load_font(FONT_CANDIDATES_BOLD, 84)
        hero_lines = wrap(scene.title, f_hero, W - 200, draw)
        line_h = 100
        total_h = len(hero_lines) * line_h
        cy = 220 + (CONTENT_BOTTOM - 220 - total_h) // 2
        for ln in hero_lines:
            _, _, right, _ = draw.textbbox((0, 0), ln, font=f_hero)
            x = (W - right) // 2
            draw.text((x, cy), ln, font=f_hero, fill=(255, 255, 255))
            cy += line_h
    else:
        title_lines = wrap(scene.title, f_title, W - 160, draw)
        y = 100
        for ln in title_lines:
            draw.text((80, y), ln, font=f_title, fill=(255, 255, 255))
            y += 54

        content_top = max(220, y + 20)
        paste_letterboxed(img, PROJECT_ROOT / (scene.image or ""),
                           (CONTENT_LEFT, content_top, CONTENT_RIGHT, CONTENT_BOTTOM))

    # Bottom subtitle band
    draw.rectangle([0, CONTENT_BOTTOM + 20, W, H], fill=SUB_BG)
    draw.rectangle([0, CONTENT_BOTTOM + 20, W, CONTENT_BOTTOM + 22], fill=ACCENT)

    sub_lines = wrap(scene.subtitle, f_sub, W - 160, draw)
    total_h = len(sub_lines) * 42
    ty = CONTENT_BOTTOM + 20 + (H - CONTENT_BOTTOM - 20 - total_h) // 2
    for ln in sub_lines:
        draw.text((80, ty), ln, font=f_sub, fill=SUB_FG)
        ty += 42

    # Small footer with scene index
    draw.text(
        (W - 200, H - 42),
        f"scene {index+1:02d} / {len(scenes()):02d}",
        font=f_footer, fill=FOOTER_COLOR,
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)


# ---------------------------------------------------------------------------
# Video assembly
# ---------------------------------------------------------------------------
def _fmt_srt_ts(seconds: float) -> str:
    hh = int(seconds // 3600)
    mm = int((seconds % 3600) // 60)
    ss = int(seconds % 60)
    ms = int(round((seconds - int(seconds)) * 1000))
    if ms == 1000:  # rounding overflow
        ss += 1
        ms = 0
    return f"{hh:02d}:{mm:02d}:{ss:02d},{ms:03d}"


def build_srt(out_srt: Path) -> None:
    """Emit a SubRip .srt aligned to per-scene durations, so the video can also
    be played with an external subtitle track (e.g. VLC, QuickTime with
    subtitle plugin, browsers with <track kind=subtitles>)."""
    lines: list[str] = []
    t = 0.0
    for i, sc in enumerate(scenes(), start=1):
        start = t
        end = t + sc.seconds - 0.05  # tiny gap so consecutive lines don't collide
        # Two-line caption: title on line 1, description on line 2
        body = f"{sc.title}\n{sc.subtitle}"
        lines.append(str(i))
        lines.append(f"{_fmt_srt_ts(start)} --> {_fmt_srt_ts(end)}")
        lines.append(body)
        lines.append("")
        t += sc.seconds
    out_srt.parent.mkdir(parents=True, exist_ok=True)
    out_srt.write_text("\n".join(lines))
    print(f"[srt]  {out_srt}  ({len(scenes())} cues, {t:.1f}s)")


def build_video(frames_dir: Path, out_path: Path, fps: int) -> None:
    """Turn frames_dir/*.png into an MP4 with per-scene durations.

    We build a concat list in ffmpeg's concat-demuxer format so each scene
    can have its own length.
    """
    concat_file = frames_dir / "concat.txt"
    lines: list[str] = []
    for i, sc in enumerate(scenes()):
        png = frames_dir / f"scene_{i:02d}.png"
        lines.append(f"file '{png.as_posix()}'")
        lines.append(f"duration {sc.seconds:.2f}")
    # ffmpeg quirk: last file must appear twice without a duration.
    last_png = frames_dir / f"scene_{len(scenes())-1:02d}.png"
    lines.append(f"file '{last_png.as_posix()}'")
    concat_file.write_text("\n".join(lines))

    cmd = [
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0", "-i", str(concat_file),
        "-vf", f"fps={fps},format=yuv420p,scale={W}:{H}:flags=lanczos",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "20",
        "-movflags", "+faststart",
        str(out_path),
    ]
    print("[ffmpeg] " + " ".join(cmd))
    subprocess.run(cmd, check=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/walkthrough.mp4")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--frames-dir", default="docs/video_frames",
                     help="Where to stage the per-scene PNG frames.")
    args = ap.parse_args(argv)

    frames_dir = PROJECT_ROOT / args.frames_dir
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True)

    all_scenes = scenes()
    print(f"[render] {len(all_scenes)} scenes → {frames_dir}")
    for i, sc in enumerate(all_scenes):
        out = frames_dir / f"scene_{i:02d}.png"
        render_scene(sc, i, out)
        print(f"  scene {i:02d}  {sc.seconds:4.1f}s  {sc.title[:70]}")

    total = sum(sc.seconds for sc in all_scenes)
    print(f"[render] total runtime: {total:.1f}s")

    out_path = PROJECT_ROOT / args.out
    build_video(frames_dir, out_path, args.fps)
    print(f"[mp4]  {out_path}  ({out_path.stat().st_size/1024/1024:.1f} MB)")

    # Sidecar SRT captions
    srt_path = out_path.with_suffix(".srt")
    build_srt(srt_path)

    # Also emit a WebM (VP9) copy for portability; smaller and plays natively
    # in every modern browser.  We just re-encode the freshly built MP4.
    webm_path = out_path.with_suffix(".webm")
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(out_path),
            "-c:v", "libvpx-vp9", "-b:v", "0", "-crf", "34",
            "-row-mt", "1", "-tile-columns", "2",
            str(webm_path),
        ],
        check=True,
    )
    print(f"[webm] {webm_path}  ({webm_path.stat().st_size/1024/1024:.1f} MB)")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main(sys.argv[1:]))
