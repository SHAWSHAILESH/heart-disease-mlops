"""Render a shell command + its captured output as a terminal-style PNG.

Used only for producing screenshots for the report. Not part of the
production pipeline.

Usage (from anywhere on the machine):

    python tools/render_terminal_png.py \
        --prompt '~/college-mlops-assignment $' \
        --cmd 'kubectl -n heart-disease get pods' \
        --output-file /tmp/kubectl.txt \
        --png screenshots/kubectl_get_pods.png
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

# macOS ships Menlo (the Terminal.app default) with the OS.
FONT_CANDIDATES = [
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/Monaco.ttf",
    "/System/Library/Fonts/Courier.ttc",
]
FONT_SIZE = 15
LINE_HEIGHT = 20
PADDING = 22
CHARW_APPROX = 9  # for wrap width sizing

BG = (30, 30, 34)          # dark chrome background
FG = (220, 220, 224)
DIM = (140, 140, 150)
PROMPT_USER = (98, 209, 150)
PROMPT_HOST = (255, 199, 108)
PROMPT_ARROW = (109, 199, 245)
COMMAND_COLOR = (255, 255, 255)


def load_font() -> ImageFont.FreeTypeFont:
    for path in FONT_CANDIDATES:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, FONT_SIZE)
            except OSError:
                continue
    return ImageFont.load_default()


def wrap_lines(lines: list[str], width_chars: int) -> list[str]:
    out: list[str] = []
    for line in lines:
        if len(line) <= width_chars or width_chars <= 0:
            out.append(line)
        else:
            for i in range(0, len(line), width_chars):
                out.append(line[i : i + width_chars])
    return out


def render(png_path: Path, prompt: str, command: str, output: str, width: int) -> None:
    font = load_font()

    # Compose the "typed" lines: prompt + cmd, then output.
    body_lines: list[str] = [f"{prompt} {command}"]
    body_lines.extend(output.rstrip("\n").split("\n"))

    # Add a subtle trailing prompt (like an interactive terminal ready for input).
    body_lines.append("")
    body_lines.append(prompt)

    width_chars = max(20, (width - 2 * PADDING) // CHARW_APPROX)
    body_lines = wrap_lines(body_lines, width_chars)

    height = 2 * PADDING + LINE_HEIGHT * len(body_lines) + 34  # +34 for chrome bar
    img = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(img)

    # Chrome bar (macOS style traffic lights)
    draw.rectangle([0, 0, width, 30], fill=(45, 45, 50))
    draw.ellipse([12, 9, 24, 21], fill=(255, 95, 87))
    draw.ellipse([32, 9, 44, 21], fill=(255, 189, 46))
    draw.ellipse([52, 9, 64, 21], fill=(39, 202, 63))
    draw.text((width // 2 - 50, 8), "Terminal — bash", font=font, fill=DIM)

    y = 34 + PADDING
    for i, line in enumerate(body_lines):
        color = FG
        if line.startswith(prompt):
            # colourise: the prompt half is green/yellow, the rest is command
            draw.text((PADDING, y), prompt, font=font, fill=PROMPT_USER)
            rest = line[len(prompt) :]
            draw.text((PADDING + len(prompt) * CHARW_APPROX, y), rest,
                      font=font, fill=COMMAND_COLOR)
        else:
            # colour cues for readability
            if line.strip().startswith(("NAME", "REPOSITORY")):
                color = PROMPT_HOST
            elif "Running" in line or "READY" in line or "(healthy)" in line or line.strip().startswith("✓"):
                color = (98, 209, 150)
            elif line.strip().startswith("{") or line.strip().startswith("["):
                color = (255, 218, 130)
            elif "ERROR" in line or "Failed" in line or "error" in line:
                color = (255, 100, 100)
            draw.text((PADDING, y), line, font=font, fill=color)
        y += LINE_HEIGHT

    png_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(png_path)
    print(f"Saved {png_path} ({img.size[0]}x{img.size[1]})")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="sshaw4@mac ~/college-mlops-assignment %")
    ap.add_argument("--cmd", required=True, help="Command shown to the reader")
    ap.add_argument("--run-cmd", help="Actual shell command executed (defaults to --cmd)")
    ap.add_argument("--output-file", help="If given, read stdout from this file instead of running --cmd")
    ap.add_argument("--png", required=True)
    ap.add_argument("--width", type=int, default=1400)
    args = ap.parse_args(argv)

    if args.output_file:
        text = Path(args.output_file).read_text()
    else:
        run_cmd = args.run_cmd or args.cmd
        proc = subprocess.run(
            ["bash", "-lc", run_cmd],
            capture_output=True, text=True, timeout=60,
        )
        text = proc.stdout + (proc.stderr if proc.returncode == 0 else "\n[stderr]\n" + proc.stderr)

    render(Path(args.png), args.prompt, args.cmd, text, args.width)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
