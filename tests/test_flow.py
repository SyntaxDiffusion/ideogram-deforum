"""Optical flow cadence and hybrid motion, without a graphics card."""
import cv2
import numpy as np

from ideogram_deforum import check, flow
from test_flight import fly


def square(x, w=96, h=96):
    """A grey textured background with a bright square whose left edge is at x."""
    rng = np.random.default_rng(0)
    im = np.repeat(cv2.GaussianBlur(rng.integers(40, 120, (h, w)).astype(np.uint8), (0, 0), 1.2)[..., None], 3, 2)
    im[30:60, x:x + 30] = 230
    return im


def left_edge(im):
    bright = (im[45, :, 0] > 175).nonzero()[0]
    return int(bright[0]), int(bright[-1]) - int(bright[0]) + 1


def test_flow_cadence_slides_instead_of_showing_two_faint_copies():
    a, b = square(10), square(30)
    middle = flow.between(a, b, 0.5)
    x, width = left_edge(middle)
    assert abs(x - 20) <= 2 and abs(width - 30) <= 3                              # one square, half way
    assert np.array_equal(flow.between(a, b, 1.0), b)


def video(path, frames=12, step=3):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 24, (96, 160))
    for t in range(frames):
        frame = np.zeros((160, 96, 3), np.uint8)
        frame[40:120, 10 + step * t:40 + step * t] = 255
        frame[:, :, 1] = cv2.GaussianBlur(np.random.default_rng(t).integers(0, 60, (160, 96)).astype(np.uint8), (0, 0), 2)   # some texture to follow
        writer.write(frame)
    writer.release()
    return path


def test_a_video_moves_the_picture_the_way_its_content_moves(tmp_path):
    clip = flow.Video(video(tmp_path / "bar.avi"), 96, 160, (0, 0, 0, 0))
    picture = square(10, 96, 160)
    moved = clip.move(5).picture(picture)
    x, _ = left_edge(moved)
    assert abs(x - 13) <= 1                                                          # the bar moved 3 pixels right, so did the picture


def test_a_whole_flight_with_both(tmp_path):
    path = video(tmp_path / "bar.avi", frames=8)
    film, _ = fly({"max_frames": 13, "prompts": {"0": "a"}, "hybrid_motion": "Optical Flow", "video_init_path": str(path),
                   "optical_flow_cadence": "DIS Medium", "diffusion_cadence": 4})
    assert [t for t, _ in film] == list(range(13)) and all(x.shape == (160, 96, 3) for _, x in film)


def test_what_cannot_start_is_said(tmp_path):
    found = "\n".join(check.errors({"prompts": {"0": "a"}, "hybrid_motion": "Optical Flow", "video_init_path": str(tmp_path / "none.mp4"),
                                    "optical_flow_cadence": "RAFT", "loop": 24, "max_frames": 120}))
    assert all(word in found for word in ("video_init_path", "loop", "optical_flow_cadence"))
