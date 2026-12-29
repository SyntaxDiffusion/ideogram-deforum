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
