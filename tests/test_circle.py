import numpy as np

from ideogram_deforum import camera, schedules
from ideogram_deforum.circle import MEET, circle, way_home
from test_flight import QUIET, StandIn


def test_the_way_home_undoes_every_move():
    s, curves, _ = schedules.plan({"max_frames": 60, "loop": 20, "translation_z": "0:(3), 59:(9)", "translation_x": "0:(2*sin(t/9))"})
    back = way_home(s, curves)
    assert np.allclose(back["translation_z"][2:21], -curves["translation_z"][59:40:-1])
    there = camera.displacement(curves, 50, None, 64, 64)                               # from frame 49 to 50 ...
    again = camera.displacement(back, 60 - 49, None, 64, 64)                            # ... and from 50 back to 49
    assert all(np.abs(a + b).max() < 0.1 * np.abs(a).max() for a, b in zip(there[:2], again[:2]))


def test_the_last_frame_leads_into_the_first():
    flight = {**QUIET, "max_frames": 60, "loop": 24, "translation_x": "0:(-2)", "prompts": {"0": "a"}, "reveal": 4}
    film = dict(circle(StandIn(), flight))
    assert sorted(film) == list(range(60)) and all(x.shape == (160, 96, 3) for x in film.values())
    assert np.abs(film[59][:, 10:62].astype(int) - film[0][:, 8:60]).mean() < 1          # one more step of 2 pixels to the left, and it is frame 0 again
    assert np.abs(film[50][:, 28:70].astype(int) - film[0][:, 8:50]).mean() < 1


def test_the_two_ways_meet_without_a_gap():
    film = dict(circle(StandIn(), {**QUIET, "max_frames": 60, "loop": 24, "prompts": {"0": "a"}}))
    steps = [np.abs(film[t].astype(int) - film[t - 1]).mean() for t in range(1, 60)]
    assert max(steps) < 2 and MEET < 24                                                  # a camera that stands still shows one picture throughout
