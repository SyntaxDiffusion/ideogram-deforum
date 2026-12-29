import numpy as np
import pytest

from ideogram_deforum import schedules


def test_plain_numbers_are_joined_by_straight_lines():
    assert np.allclose(schedules.series("0:(0), 10:(5), 20:(0)", 21)[[0, 5, 10, 15, 20]], [0, 2.5, 5, 2.5, 0])


def test_a_formula_runs_until_the_next_key():
    values = schedules.series("0:(2*sin(t/5)), 10:(1), 20:(1)", 21)
    assert np.allclose(values[:10], 2 * np.sin(np.arange(10) / 5)) and np.allclose(values[10:], 1)


def test_a_number_ramps_up_to_a_later_formula_as_in_deforum():
    assert np.isclose(schedules.series("0:(0), 10:(4*cos(0))", 11)[5], 2)


def test_formulas_know_the_last_frame_and_the_seed():
    assert schedules.series("0:(max_f), 1:(s)", 2, seed=7).tolist() == [1, 7]


@pytest.mark.parametrize("text", ["0:(__import__('os'))", "0:(t.real)", "0:(open)", "0:([1][0])"])
def test_nothing_but_arithmetic_is_run(text):
    with pytest.raises((ValueError, SyntaxError)):
        schedules.series(text, 2)


def test_prompts_travel():
    s, _, ignored = schedules.plan({"max_frames": 60, "prompts": {"0": "a", "40": "b"}, "travel": 20, "sampler": "euler"})
    assert schedules.shares(s, 20) == [(1.0, "a")] and schedules.shares(s, 40) == [(1.0, "b")] and ignored == ["sampler"]
    assert [round(share, 2) for share, _ in schedules.shares(s, 30)] == [0.5, 0.5]


def test_one_strength_is_lowered_while_prompts_travel_but_a_schedule_is_left_alone():
    flight = {"max_frames": 100, "prompts": {"0": "a", "60": "b"}, "travel": 30, "strength_schedule": "0:(0.6)", "travel_strength": 0.35}
    strength = schedules.plan(flight)[1]["strength_schedule"]
    assert strength[20] == strength[80] == 0.6 and np.allclose(strength[40:55], 0.35)
    assert np.ptp(schedules.plan({**flight, "travel_strength": None})[1]["strength_schedule"]) == 0
    assert schedules.plan({**flight, "strength_schedule": "0:(0.7), 50:(0.5)"})[1]["strength_schedule"][50] == 0.5


def test_prompts_lose_their_negative_part_and_may_be_structured():
    prompts = schedules.plan({"prompts": {"0": " a beautiful durian --neg nsfw, nude", "50": {"high_level_description": "a sign that says \u201cHI\u201d"}}})[0]["prompts"]
    assert prompts == {0: "a beautiful durian", 50: '{"high_level_description":"a sign that says \u201cHI\u201d"}'}


def test_every_prompt_can_have_its_own_travel_time():
    s = schedules.plan({"max_frames": 121, "prompts": {"0": "a", "50": "b", "100": "c"}, "travel": "0:(10), 50:(10), 51:(40)"})[0]
    assert [len(schedules.shares(s, t)) for t in (39, 40, 41, 50, 60, 61, 99, 100)] == [1, 1, 2, 1, 1, 2, 2, 1]


def test_keys_may_be_formulas():
    curve = schedules.series('0:(6), "max_f-10":(6), "max_f":(0)', 61)
    assert curve[50] == 6 and curve[60] == 0 and curve[55] == 3
