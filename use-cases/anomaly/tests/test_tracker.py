"""Tests of the counting with synthetic box sequences, 24 pictures per second."""

import numpy as np
import pytest

from anomaly_app.tracker import DefectTracker
from edge_video.detector import Detection

FPS = 24
SPEED = 0.2  # picture widths per second


def box(x, y=0.5):
    return Detection("defect", 0.9, x - 0.04, y - 0.06, x + 0.04, y + 0.06)


def move(tracker, starts, seconds, misses=0.0, seed=0, t=0.0):
    """Defects which move from right to left, starts are their positions at the beginning."""
    random = np.random.default_rng(seed)
    for number in range(round(seconds * FPS)):
        positions = [start - SPEED * number / FPS for start in starts]
        tracker.update([box(x) for x in positions if 0 < x < 1 and random.random() >= misses], t + number / FPS, True)
    return t + seconds


@pytest.mark.parametrize("seed", range(5))
def test_a_passing_defect_is_counted_once(seed):
    tracker = DefectTracker()
    move(tracker, [1.0], 6, misses=0.3, seed=seed)
    assert tracker.defects == 1


def test_left_to_right():
    tracker = DefectTracker(direction=1)
    for number in range(100):
        tracker.update([box(0.05 + number * 0.008)], number / FPS, True)
    assert tracker.defects == 1


def test_flicker_is_not_counted():
    random = np.random.default_rng(0)
    tracker = DefectTracker()
    for number in range(300):
        found = [box(*random.uniform(0.05, 0.95, 2))] if number % 10 == 0 else []
        tracker.update(found, number / FPS, True)
    assert tracker.defects == 0


@pytest.mark.parametrize("seed", range(5))
def test_two_defects_close_to_each_other(seed):
    tracker = DefectTracker()
    move(tracker, [1.0, 1.25], 8, misses=0.2, seed=seed)
    assert tracker.defects == 2


def test_every_pass_is_counted():
    tracker = DefectTracker()
    end = move(tracker, [1.0], 6)
    move(tracker, [1.0], 6, t=end + 5)
    assert tracker.defects == 2


def test_standing_belt_and_reset():
    tracker = DefectTracker()
    random = np.random.default_rng(0)
    for number in range(30 * FPS):
        tracker.update([box(0.5)] if random.random() < 0.4 else [], number / FPS, False)
    assert tracker.defects == 1
    tracker.reset()
    # Not seen for longer than a track lives, while the belt stands
    tracker.update([], 33.0, False)
    move(tracker, [0.5], 4, t=33.1)
    assert tracker.defects == 0


def test_long_gap_while_standing():
    tracker = DefectTracker()
    for number in range(5):
        tracker.update([box(0.5)], number / FPS, False)
    for number in range(5 * FPS):
        tracker.update([], 1 + number / FPS, False)
    move(tracker, [0.5], 4, t=6.0)
    assert tracker.defects == 1


def test_random_flickers_on_a_standing_belt_are_not_counted():
    tracker = DefectTracker()
    random = np.random.default_rng(0)
    for number in range(300):  # a single-picture false box in every 2 seconds for 10 minutes
        tracker.update([box(random.uniform(0.1, 0.9), random.uniform(0.1, 0.9))], 2.0 * number, False)
    assert tracker.defects == 0
