"""Reference building under synthetic angle noise (P0-05). Logic checks only, not evidence of real accuracy."""
import math
import random

import pytest

from kineedge import reference as refs


def demo(noise, seed, rest=15.0, peak=120.0, step=66, lead=800, rep_ms=1600):
    """Hold still, one raise and return, hold still; Gaussian noise of `noise` degrees on every sample."""
    rng, t, out = random.Random(seed), 0, []
    for _ in range(lead // step):
        out.append((t, rest + rng.gauss(0, noise))); t += step
    n = rep_ms // step
    for i in range(n):
        out.append((t, rest + (peak - rest) * math.sin(math.pi * i / (n - 1)) + rng.gauss(0, noise))); t += step
    for _ in range(lead // step):
        out.append((t, rest + rng.gauss(0, noise))); t += step
    return out


def outcome(samples):
    try:
        refs.build_reference(samples, "left")
        return "ok"
    except ValueError as exc:
        return str(exc)


def test_noisy_demonstrations_are_accepted():
    # Before the fix: 71/100 at 3 degrees of noise.
    results = [outcome(demo(3.0, seed)) for seed in range(100)]
    assert results.count("ok") >= 95


def test_rest_after_the_movement_is_never_taken_as_the_start():
    # Before the fix, a noisy start made the search settle on the rest *after* the raise
    # and the user was told the 105-degree movement was "too small".
    for seed in range(100):
        result = outcome(demo(5.0, seed))
        assert "too small" not in result, (seed, result)


def test_rest_level_comes_from_before_the_raise():
    samples = demo(0.0, 0, rest=15.0)
    # A different, higher resting angle after the movement must not be used.
    samples = [(t, a if t < 2400 else 40.0) for t, a in samples]
    ref = refs.build_reference(samples, "left")
    assert ref["rest_deg"] == pytest.approx(15.0, abs=0.5)


def test_continuous_motion_without_a_hold_is_rejected():
    for seed in range(20):
        rng = random.Random(seed)
        moving = [(i * 66, 67.5 - 52.5 * math.cos(2 * math.pi * i * 66 / 1600) + rng.gauss(0, 2)) for i in range(60)]
        assert outcome(moving).startswith("No steady starting position")


def test_standing_still_reports_too_small_movement():
    rng = random.Random(1)
    still = [(i * 66, 15 + rng.gauss(0, 2)) for i in range(60)]
    assert "too small" in outcome(still)
