"""python -m ideogram_deforum FLIGHT.json --check       read the flight and warn about mistakes, takes a second
python -m ideogram_deforum FLIGHT.json               the flight, 576x1024
python -m ideogram_deforum FLIGHT.json --large       the flight again at full size. Two cards can share it: --frames 0-299 on one, --frames 300-616 on the other
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

parser = argparse.ArgumentParser(prog="python -m ideogram_deforum", description="Deforum for Ideogram 4.6", epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("flight", type=Path, help="settings file, in Deforum's format")
parser.add_argument("--check", action="store_true", help="only read the flight: what it does and what may go wrong")
parser.add_argument("--out", type=Path, help="folder for the frames and the film (default: out/<name of the flight>)")
parser.add_argument("--gpu", default="0")
parser.add_argument("--first", type=Path, help="a picture to start from")
parser.add_argument("--until", type=int, help="stop after this many frames, for a quick look")
parser.add_argument("--resume", type=int, default=0, help="go on from this frame with the settings as they are now; everything before it stays")
parser.add_argument("--large", action="store_true", help="paint the finished flight again at full size")
parser.add_argument("--frames", help="with --large: only these frames, for example 0-299")
parser.add_argument("--music", type=Path, help="a song to put under the film")
parser.add_argument("--from", dest="music_from", type=float, default=0, help="where in the song the film starts, in seconds")
parser.add_argument("--film", action="store_true", help="paint nothing, only put the finished frames together again, for example with other music")
args = parser.parse_args()
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

import cv2  # noqa: E402  (the card has to be chosen before torch is loaded)

from . import camera, check, picture, schedules  # noqa: E402

settings = json.loads(args.flight.read_text(encoding="utf-8"))
problems = check.errors(settings)
if problems:
    sys.exit("\n".join(["This flight cannot start:", *(f"- {problem}" for problem in problems)]))
print("\n".join(check.summary(settings)))
for warning in check.warnings(settings):
    print("warning:", warning)
if args.check:
    sys.exit(0)
if not shutil.which("ffmpeg"):
    sys.exit("ffmpeg is missing, and without it there is no film. Windows: winget install ffmpeg. Linux: sudo apt install ffmpeg. Then open a new terminal.")
for path in (args.first, args.music):
    if path and not path.is_file():
        sys.exit(f"There is no file {path}")

s, curves, _ = schedules.plan(settings)
out = args.out or Path("out") / args.flight.stem
small, big, flown = out / "frames", out / "large", out / "camera.json"                  # camera.json: every move as it was really made, steering included


def film(frames, name):
    sound = ["-ss", str(args.music_from), "-i", str(args.music), "-shortest", "-c:a", "aac", "-b:a", "320k"] if args.music else []
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(s["fps"]), "-i", str(frames / "%05d.png"), *sound, "-c:v", "libx264", "-crf", "15", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(name)], check=True)
    print(name)


if args.film:
    frames, name = (big, f"{args.flight.stem}_large.mp4") if args.large else (small, f"{args.flight.stem}.mp4")
    if not (frames / "00000.png").exists():
        sys.exit(f"There are no finished frames in {frames}")
    film(frames, out / name)
    sys.exit(0)

import torch  # noqa: E402

if not torch.cuda.is_available():
    sys.exit("PyTorch finds no NVIDIA card. Usually it was installed without CUDA: pip install torch --index-url https://download.pytorch.org/whl/cu130")

from .enlarge import enlarge  # noqa: E402
from .flight import fly  # noqa: E402
from .model import Ideogram  # noqa: E402

OVERLAP = 12                                                                            # frames that two parts of a large film share, to cross over between them
if flown.exists() and (args.resume or args.large):
    for name, values in json.loads(flown.read_text()).items():
        curves[name][:args.resume or None] = values[:args.resume or None]


def read(path):
    """A frame. If another card is still painting it, wait."""
    while not path.exists():
        time.sleep(1)
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def write(path, image):
    unfinished = path.with_name("unfinished_" + path.name)
    cv2.imwrite(str(unfinished), cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1])
    unfinished.replace(path)


def progress(frames, folder):
    start = time.time()
    for n, (t, image) in enumerate(frames, 1):
        write(folder(t), image)
        if n % 24 == 1:
            print(f"frame {t}, {(time.time() - start) / n:.1f} s per frame", flush=True)
        yield t


def small_film():
    small.mkdir(parents=True, exist_ok=True)
    print(f"painting {camera.margins(s, curves)} pixels beyond the picture (left, right, top, bottom)")
    stills = {}
    if s["palettes"] == "travel" and s["color_coherence"] != "None":
        for i, prompt in enumerate(prompts):                                            # one still per prompt: its colours are what the flight aims for there
            stills[prompt] = model.paint([(1.0, prompt)], s["W"], s["H"], s["steps"], s["seed"])
            write(out / f"still_{i}.png", stills[prompt])
    before = read(small / f"{args.resume - 1:05d}.png") if args.resume else None
    for t in progress(fly(model, settings, depth, read(args.first) if args.first else None, stills, args.resume, before, curves), lambda t: small / f"{t:05d}.png"):
        if args.until and t + 1 >= args.until:
            break
    flown.write_text(json.dumps({name: [round(float(v), 5) for v in values] for name, values in curves.items()}))
    film(small, out / f"{args.flight.stem}.mp4")


def large_film():
    frames = args.until or s["max_frames"]
    begin, end = (int(n) for n in args.frames.split("-")) if args.frames else (0, frames - 1)
    (big / "join").mkdir(parents=True, exist_ok=True)
    size = tuple(round(n * 15 / 8 / 16) * 16 for n in (s["W"], s["H"]))
    print(f"frames {begin} to {end} at {size[0]}x{size[1]}")
    pictures = enlarge(model, settings, lambda t: read(small / f"{t:05d}.png"), depth, size, begin, min(end + 1 + OVERLAP, frames), curves=curves)
    for _ in progress(pictures, lambda t: (big if t <= end else big / "join") / f"{t:05d}.png"):
        pass
    if len(list(big.glob("[0-9]*.png"))) < frames:
        return print("the other part is still missing; whoever finishes last puts the film together")
    shared = sorted((big / "join").glob("[0-9]*.png"))
    for path in shared:                                                                 # both parts painted these: cross over from one to the other
        t = int(path.stem)
        run = [int(p.stem) for p in shared if abs(int(p.stem) - t) < OVERLAP]
        first = next(n for n in range(t, -1, -1) if n - 1 not in run)
        write(big / path.name, picture.cross(read(path), read(big / path.name), (t - first + 1) / (OVERLAP + 1)))
    for path in shared:
        path.unlink()
    film(big, out / f"{args.flight.stem}_large.mp4")


prompts = list(dict.fromkeys(s["prompts"].values()))
model, depth = Ideogram(prompts), None
if s["animation_mode"] == "3D":
    from .depth import Depth
    depth = Depth()
large_film() if args.large else small_film()
