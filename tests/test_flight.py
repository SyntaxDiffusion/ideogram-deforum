"""The whole loop, with a stand-in for the model: it leaves the picture alone and paints everything unknown plain red."""
import numpy as np

from ideogram_deforum import flight, schedules

RED = np.array([255, 0, 0], np.uint8)


class StandIn:
    def __init__(self):
        self.calls = []

    def paint(self, prompts, w, h, steps, seed):
        return np.random.default_rng(seed).integers(60, 190, (h, w, 3), np.uint8)

    def repaint(self, picture, prompts, w, h, start, steps, seed, unknown=None):
        self.calls.append((prompts, round(start, 2), seed, unknown is not None))
        assert picture.shape == (h, w, 3) and picture.dtype == np.uint8
        return picture if unknown is None else np.where(unknown[..., None] > 0, RED, picture)


QUIET = {"W": 96, "H": 160, "animation_mode": "2D", "noise_schedule": "0:(0)", "amount_schedule": "0:(0)", "color_coherence": "None", "diffusion_cadence": 2, "reveal": 8}


def fly(settings, **more):
    model = StandIn()
    return list(flight.fly(model, {**QUIET, **settings}, **more)), model


def test_a_sideways_flight_moves_exactly_as_asked_and_brings_new_ground():
    film, model = fly({"max_frames": 13, "translation_x": "0:(-6)", "prompts": {"0": "a"}})
    assert [t for t, _ in film] == list(range(13)) and all(x.shape == (160, 96, 3) for _, x in film)
    assert np.abs(film[12][1][:, :20].astype(int) - film[0][1][:, 72:92]).mean() < 2             # 12 moves of 6 pixels
    margin = 32                                                                                   # painted beyond the picture from the start
    assert (film[12][1][:, 96 - 72 + margin:] == RED).all(2).mean() > 0.98                        # everything after that was invented, nothing was stretched
    assert any(call[3] for call in model.calls)


def test_seeds_change_and_prompts_blend():
    _, model = fly({"max_frames": 21, "prompts": {"0": "a", "20": "b"}, "travel": 10, "strength_schedule": "0:(0.65)", "travel_strength": None})
    assert len({call[2] for call in model.calls}) == len(model.calls) and {call[1] for call in model.calls} == {0.28}
    assert [len(call[0]) for call in model.calls] == [1, 1, 1, 1, 1, 2, 2, 2, 2, 1]


def test_a_flight_can_start_from_any_picture_and_be_resumed():
    mine = np.full((400, 300, 3), 77, np.uint8)
    film, _ = fly({"max_frames": 5, "translation_x": "0:(-2)"}, first=mine)
    assert (film[0][1] == 77).all()
    rest, _ = fly({"max_frames": 9, "translation_x": "0:(-2)"}, begin=4, before=film[3][1])
    assert [t for t, _ in rest] == [4, 5, 6, 7, 8]


def test_the_camera_that_was_really_flown_is_reported():
    settings = {"max_frames": 8, "animation_mode": "3D", "translation_z": "0:(5)", "steer": "0:(1)"}
    _, curves, _ = schedules.plan({**QUIET, **settings})
    way_on_the_right = np.clip(np.tile(np.linspace(1, 0, 96), (160, 1)), 0, 1).astype(np.float32)
    fly({**settings}, depth=lambda x: np.resize(way_on_the_right, x.shape[:2]), curves=curves)
    assert curves["rotation_3d_y"][5:].min() > 0


def test_a_3d_flight_with_colours_noise_and_sharpening_runs():
    still = StandIn().paint(None, 96, 160, 12, 5)
    film, _ = fly({"max_frames": 6, "animation_mode": "3D", "translation_z": "0:(6)", "color_coherence": "LAB", "noise_schedule": "0:(0.065)", "amount_schedule": "0:(0.1)", "prompts": {"0": "a", "4": "b"}, "travel": 3},
                  depth=lambda x: np.full(x.shape[:2], 0.5, np.float32), stills={"a": still, "b": 255 - still})
    assert len(film) == 6 and all(x.dtype == np.uint8 and x.shape == (160, 96, 3) for _, x in film)
