import json
from pathlib import Path

import pytest

from ideogram_deforum import check


@pytest.mark.parametrize("flight", sorted((Path(__file__).parents[1] / "flights").glob("*.json")), ids=lambda path: path.stem)
def test_the_flights_in_this_repository_are_clean(flight):
    settings = json.loads(flight.read_text(encoding="utf-8"))
    assert check.errors(settings) == [] and check.warnings(settings) == [] and check.summary(settings)


def test_what_cannot_start_is_said():
    found = "\n".join(check.errors({"W": 500, "animation_mode": "4D", "translation_z": "0:(foo)", "prompts": {}}))
    assert all(word in found for word in ("W is 500", "animation_mode", "unknown name 'foo'", "prompts"))


def test_what_is_probably_not_meant_is_said():
    found = "\n".join(check.warnings({"max_frames": 120, "translation_x": "0:(0), 96:(-34*exp(-(t%24)/5))", "rotation_3d_z": "0:(0.9)", "prompts": {"0": "a", "60": "b", "200": "c"}, "travel": 80, "sampler": "euler"}))
    assert all(word in found for word in ("sampler", "never reached", "only 60 between", "add 95:(0)", "tilted by 108"))


def test_the_example_in_the_readme_is_the_flight_in_the_repository():
    root = Path(__file__).parents[1]
    readme = (root / "README.md").read_text(encoding="utf-8")
    example = readme.split("```json\n")[1].split("```")[0]
    assert json.loads(example) == json.loads((root / "flights" / "first_flight.json").read_text(encoding="utf-8"))


def test_every_setting_is_in_the_readme():
    from ideogram_deforum import schedules
    readme = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf-8")
    known = {"rotation_3d_y": "`_y`", "rotation_3d_z": "`_z`"}
    internal = {"transform_center_x", "transform_center_y", "fov_schedule", "contrast_schedule", "amount_schedule", "sigma_schedule", "noise_type", "color_coherence", "seed_behavior", "border", "reveal", "torn"}
    assert [name for name in schedules.DEFAULTS if known.get(name, f"`{name}`") not in readme and name not in internal] == []


@pytest.mark.parametrize("settings, said", [
    ({"margin": 48}, "margin is 48"), ({"margin": [20, 20, 20, 20]}, "multiples of 16"), ({"steps": "many"}, "not a number"),
    ({"translation_z": "0:(6), 30:9"}, "cannot read '30:9'"), ({"translation_z": "0:(6, 30:(2)"}, "not closed"), ({"translation_z": "500:(6)"}, "comes after the last frame")])
def test_mistakes_are_explained(settings, said):
    assert said in "\n".join(check.errors({"prompts": {"0": "a"}, **settings}))


def test_ordinary_files_are_not_refused():
    odd = {"diffusion_cadence": "2", "seed": "-1", "max_frames": 60, "translation_x": "0:(0), 90:(5*sin(t/10))", "translation_z": '0:(6), "max_f-10":(6), "max_f":(0)', "prompts": {"0": "{{masterpiece}}, a forest path"}}
    assert check.errors(odd) == [] and "{{masterpiece}}" in "\n".join(check.summary(odd)) and isinstance(check.warnings(odd), list)
