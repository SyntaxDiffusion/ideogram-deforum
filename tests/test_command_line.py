"""What people type, from the first check to the finished film. The model is a stand-in, everything else is real."""
import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
FLIGHT = ROOT / "flights" / "first_flight.json"
pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is not installed")


def run(*arguments):
    return subprocess.run([sys.executable, "-m", "ideogram_deforum", *map(str, arguments)], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")


def flight(folder, name="trip", encoding="utf-8", **settings):
    path = folder / f"{name}.json"
    path.write_text(json.dumps({"W": 64, "H": 96, "translation_z": "0:(4)", "prompts": {"0": "a"}, **settings}, ensure_ascii=False), encoding=encoding)
    return path


def fly(path, *arguments):
    """Returns the output folder and everything that was printed."""
    out = path.parent / "out"
    done = subprocess.run([sys.executable, str(ROOT / "tests" / "fly_without_card.py"), str(path), "--out", str(out), *map(str, arguments)], capture_output=True, text=True, encoding="utf-8", timeout=60)
    return out, done.stdout + done.stderr


def length(film, stream="v"):
    return int(subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", stream, "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(film)], capture_output=True, text=True).stdout.split(",")[0] or 0)


def test_check_needs_nothing_else():
    result = run(FLIGHT, "--check")
    assert result.returncode == 0 and "72 frames" in result.stdout and "warning" not in result.stdout


def test_what_is_missing_is_noticed_before_the_model_is_loaded(tmp_path):
    for option in ("--music", "--first"):
        result = run(FLIGHT, option, "nowhere.file")
        assert result.returncode == 1 and "There is no file nowhere.file" in result.stderr
    assert "Frame 0 is missing" in run(FLIGHT, "--large", "--out", tmp_path).stderr
    assert "Frame 0 is missing" in run(FLIGHT, "--resume", "30", "--out", tmp_path).stderr
    assert "no finished frames" in run(FLIGHT, "--film", "--out", tmp_path).stderr


def test_a_film_has_only_the_frames_of_its_own_flight(tmp_path):
    fly(flight(tmp_path, max_frames=20))
    out, _ = fly(flight(tmp_path, max_frames=12))
    assert length(out / "trip.mp4") == 12
    fly(flight(tmp_path, max_frames=20), "--until", 5)
    assert length(out / "trip.mp4") == 5


def test_every_language_and_every_folder(tmp_path):
    (tmp_path / "forêt_森").mkdir()
    picture = tmp_path / "forêt_森" / "wald_ü.png"
    cv2.imencode(".png", np.full((96, 64, 3), 90, np.uint8))[1].tofile(picture)
    out, said = fly(flight(tmp_path / "forêt_森", "été", encoding="utf-8-sig", max_frames=6, prompts={"0": "霧の森の小道"}), "--first", picture)
    assert "霧の森の小道" in said and length(out / "été.mp4") == 6


def test_a_stopped_flight_remembers_its_camera(tmp_path):
    fly(flight(tmp_path, max_frames=30, translation_z="0:(3)"), "--until", 10)
    out, _ = fly(flight(tmp_path, max_frames=40, translation_z="0:(8)"), "--resume", 10)
    z = json.loads((out / "camera.json").read_text())["translation_z"]
    assert z[:10] == [3] * 10 and z[10:] == [8] * 30 and length(out / "trip.mp4") == 40


def test_a_loop_is_flown_resumed_and_enlarged(tmp_path):
    trip = flight(tmp_path, max_frames=60, loop=20, steer="30:(1)", travel="20:(10), 30:(6)", prompts={"0": "a", "20": "b", "40": "a"})
    out, said = fly(trip)
    assert length(out / "trip.mp4") == 60, said
    seen = [cv2.imread(str(out / "frames" / f"{t:05d}.png")).astype(int) for t in range(60)]
    steps = [np.abs(b - a).mean() for a, b in zip(seen, seen[1:] + seen[:1])]
    assert steps[-1] < 1.5 * np.median(steps[-12:-1])                                    # from the last frame to the first is a step like any other
    fly(trip, "--resume", 55)
    assert "the other part is still missing" in fly(trip, "--large", "--frames", "0-29")[1]
    assert length(fly(trip, "--large", "--frames", "30-59")[0] / "trip_large.mp4") == 60


def test_music_never_shortens_a_film(tmp_path):
    out, _ = fly(flight(tmp_path, max_frames=48))
    song = tmp_path / "it's a song (really).wav"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=1", str(song)], check=True)
    for start in (0, 0.5, 45):
        fly(tmp_path / "trip.json", "--film", "--music", song, "--from", start)
        assert length(out / "trip.mp4") == 48 and length(out / "trip.mp4", "a") > 0


def test_a_flight_survives_a_program_that_keeps_reading_its_camera_log(tmp_path):
    trip, log, done = flight(tmp_path, max_frames=40), tmp_path / "out" / "camera.json", threading.Event()

    def nosy():
        while not done.is_set():
            try:
                with open(log) as file:
                    file.read(100)
                    time.sleep(0.05)
            except OSError:
                time.sleep(0.001)

    readers = [threading.Thread(target=nosy) for _ in range(3)]
    for reader in readers:
        reader.start()
    out, said = fly(trip)
    done.set()
    for reader in readers:
        reader.join()
    assert length(out / "trip.mp4") == 40, said
