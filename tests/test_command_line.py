"""The command line up to the point where it needs a graphics card."""
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
FLIGHT = ROOT / "flights" / "first_flight.json"
needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is not installed")


def run(*arguments):
    return subprocess.run([sys.executable, "-m", "ideogram_deforum", *map(str, arguments)], cwd=ROOT, capture_output=True, text=True)


def test_check_needs_nothing_else():
    result = run(FLIGHT, "--check")
    assert result.returncode == 0 and "72 frames" in result.stdout and "warning" not in result.stdout


@needs_ffmpeg
def test_a_wrong_path_is_noticed_before_the_flight():
    for option in ("--music", "--first"):
        result = run(FLIGHT, option, "nowhere.file")
        assert result.returncode == 1 and "There is no file nowhere.file" in result.stderr


@needs_ffmpeg
def test_finished_frames_become_a_film_with_music(tmp_path):
    assert "no finished frames" in run(FLIGHT, "--film", "--out", tmp_path).stderr
    (tmp_path / "frames").mkdir()
    for t in range(12):
        cv2.imwrite(str(tmp_path / "frames" / f"{t:05d}.png"), np.full((64, 48, 3), 20 * t, np.uint8))
    song = tmp_path / "it's a song (really).wav"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=3", str(song)], check=True)
    result = run(FLIGHT, "--film", "--out", tmp_path, "--music", song, "--from", "1")
    streams = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(tmp_path / "first_flight.mp4")], capture_output=True, text=True).stdout.split()
    assert result.returncode == 0 and streams == ["video", "audio"]
