import cv2
import numpy as np

from ideogram_deforum import picture, schedules


def photo(seed=0):
    rng = np.random.default_rng(seed)
    return picture.to_bytes(cv2.resize(rng.random((9, 6, 3), np.float32), (96, 144), interpolation=cv2.INTER_CUBIC) * 255)


def test_matching_a_picture_to_itself_changes_nothing_even_after_many_rounds():
    start = photo()
    colours, x = picture.palette(start), start
    for _ in range(40):
        x = picture.match(x, colours)
    assert np.abs(x.astype(int) - start).mean() < 0.5


def test_matching_moves_a_picture_to_the_other_palette():
    a, b = photo(1), picture.to_bytes(photo(2) * 0.5)
    assert abs(float(picture.match(a, picture.palette(b)).mean()) - float(b.mean())) < 3


def test_frames_in_between_keep_their_fine_detail():
    rng = np.random.default_rng(3)
    a, b = (picture.to_bytes(128 + 40 * rng.standard_normal((96, 96, 3))) for _ in range(2))
    fine = lambda x: float((x.astype(np.float32) - cv2.GaussianBlur(x.astype(np.float32), (0, 0), 2)).std())
    assert fine(picture.cross(a, b, 0.5)) > 0.9 * fine(a)


def test_noise_is_repeatable():
    assert np.array_equal(picture.add_noise(photo(), 0.1, 5), picture.add_noise(photo(), 0.1, 5))


def test_matching_a_picture_to_itself_moves_no_single_pixel():
    """The rarest colours are where a palette goes wrong first: a few pixels that turn bright red are enough to spoil a flight."""
    start = photo()
    assert np.abs(picture.match(start, picture.palette(start)).astype(int) - start).max() <= 2


def test_a_palette_ends_at_the_strongest_colour_of_the_picture():
    grey = np.full((64, 64, 3), 128, np.uint8)
    grey[:4] = 90
    level = picture.palette(grey)
    assert abs(level[1]).max() < 1 and abs(level[2]).max() < 1 and level[0].max() < 60


def test_matching_takes_its_amount_from_a_schedule():
    amount = schedules.series("0:(0.6)", 4)[0]                                          # a NumPy number: with NumPy 2 it turned the picture into a type OpenCV refuses
    assert picture.match(photo(1), picture.palette(photo(2)), amount).dtype == np.uint8
