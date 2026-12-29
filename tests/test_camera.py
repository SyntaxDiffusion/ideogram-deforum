import json
from pathlib import Path

import numpy as np

from ideogram_deforum import camera, schedules

REFERENCE = json.loads((Path(__file__).parent / "deforum_camera.json").read_text())


def curves(**moves):
    return schedules.plan({"max_frames": 1, **{name: f"0:({value})" for name, value in moves.items()}})[1]


def test_3d_camera_matches_deforum():
    """The numbers in deforum_camera.json come from Deforum's own code (sd-webui-deforum, transform_image_3d_new)."""
    w, h = REFERENCE["width"], REFERENCE["height"]
    near = (np.arange(w * h).reshape(h, w) * 37 % 100) / 100
    for case in REFERENCE["moves"]:
        dx, dy, _ = camera.displacement(curves(**case["move"]), 0, near, w, h)
        assert np.allclose(dx.ravel(), case["dx"], atol=1e-4) and np.allclose(dy.ravel(), case["dy"], atol=1e-4), case["move"]


def test_2d_shift_is_exact_and_carries_the_rest_over():
    picture, carry = np.random.default_rng(0).integers(0, 255, (64, 48, 3), np.uint8), [0.0, 0.0]
    c = schedules.plan({"max_frames": 4, "translation_x": "0:(2.5)"})[1]
    for t in range(4):
        picture_moved = camera.move_2d(c, t, 48, 64, carry).picture(picture if t == 0 else picture_moved)
    assert np.array_equal(picture_moved[:, 10:], picture[:, :-10])


def test_near_things_slide_over_the_background_and_leave_a_gap():
    near = np.zeros((128, 128), np.float32)
    near[:, 50:70] = 1
    move = camera.move_3d(curves(translation_x=24), 0, near, 128, 128)
    painted = move.painted(np.ones((128, 128), np.float32))
    edge = painted[64, 20:110]
    assert 0.02 < (edge == 0).mean() < 0.3                                                # uncovered behind the pillar, nowhere else in the middle
    assert painted[:, -3:].max() == 0                                                     # and at the side the camera moves towards


def test_margins_cover_what_two_repaints_uncover():
    s, c, _ = schedules.plan({"max_frames": 30, "animation_mode": "2D", "translation_x": "0:(-8)", "diffusion_cadence": 2})
    left, right, top, bottom = camera.margins(s, c)
    assert (left, top, bottom) == (0, 0, 0) and right >= 24


def test_the_helm_brings_the_way_ahead_back_to_the_middle():
    c, helm, x, y = schedules.plan({"max_frames": 90, "steer": "0:(1)"})[1], camera.Helm(), 0.7, 0.5
    across, down = np.meshgrid(np.linspace(-1, 1, 101), np.linspace(-1, 1, 101))
    for t in range(1, 90):
        helm.turn(c, t, np.clip(np.hypot(across - x, down - y), 0, 1).astype(np.float32))
        dx, dy, _ = camera.displacement(c, t, np.full((101, 101), 0.5, np.float32), 101, 101)
        i, j = (int(np.clip((v + 1) * 50, 0, 100)) for v in (x, y))
        x, y = x + dx[j, i] / 50, y + dy[j, i] / 50
    assert np.hypot(x, y) < 0.15
