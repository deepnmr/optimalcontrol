"""Tests for analytical ROPE helper formulas."""

import math

import numpy as np
import numpy.testing as npt
import pytest

from optimalcontrol.rope import (
    inept_max_efficiency,
    rope_finite_efficiency,
    rope_g,
    rope_gain_over_inept,
    rope_switching_time,
    rope_Tcrit,
    rope_V,
    rope_waveform,
)


def test_rope_g_no_relaxation_limit() -> None:
    npt.assert_allclose(rope_g(n=0.0), 1.0, rtol=1e-8)


@pytest.mark.parametrize("n", [1e8, 1e308])
def test_rope_g_strong_relaxation_limit(n: float) -> None:
    npt.assert_allclose(n * rope_g(n), 0.5, rtol=1e-14)


def test_inept_max_efficiency_no_relaxation_limit() -> None:
    npt.assert_allclose(inept_max_efficiency(n=0.0, J_hz=100.0), 1.0, rtol=1e-8)


def test_rope_gain_over_inept_no_relaxation_limit() -> None:
    npt.assert_allclose(rope_gain_over_inept(n=0.0, J_hz=100.0), 1.0, rtol=1e-8)


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_rope_V_preserves_scale(scale: float) -> None:
    value = rope_V(3 * scale, 4 * scale, n=0.0)
    npt.assert_allclose(value, 5 * scale, rtol=1e-14, atol=0.0)


def test_rope_V_unit_second_coordinate() -> None:
    npt.assert_allclose(rope_V(r1=0.0, r2=1.0, n=1.0), 1.0, rtol=1e-8)


def test_rope_Tcrit_matches_appendix_b_value() -> None:
    expected = math.atan2(1.0, 2.0) / (math.pi * 100.0)

    npt.assert_allclose(rope_Tcrit(n=1.0, J_hz=100.0), expected, rtol=1e-12)


def test_rope_finite_efficiency_approaches_unconstrained_limit() -> None:
    n = 1.0
    J_hz = 100.0

    finite_efficiency = rope_finite_efficiency(T=10.0 / J_hz, n=n, J_hz=J_hz)

    npt.assert_allclose(finite_efficiency, rope_g(n), rtol=1e-8)


def test_rope_waveform_samples_phase_ii_controls() -> None:
    n = 1.0
    J_hz = 100.0
    T = 0.263 / J_hz
    dt = T / 20.0

    waveform = rope_waveform(T=T, n=n, J_hz=J_hz, dt=dt)

    expected_length = math.ceil(T / dt)
    for values in waveform.values():
        assert len(values) == expected_length

    switching_time = rope_switching_time(T=T, n=n, J_hz=J_hz)
    times = waveform["times"]
    phase2_mask = (times >= switching_time) & (times <= T - switching_time)

    assert np.any(phase2_mask)
    npt.assert_allclose(waveform["u1"][phase2_mask], 1.0, rtol=1e-12)
    npt.assert_allclose(waveform["u2"][phase2_mask], 1.0, rtol=1e-12)


def test_rope_switching_time_rejects_duration_at_or_below_Tcrit() -> None:
    Tcrit = rope_Tcrit(n=1.0, J_hz=100.0)

    with pytest.raises(ValueError, match="T must be greater than T_crit"):
        rope_switching_time(T=Tcrit, n=1.0, J_hz=100.0)

    with pytest.raises(ValueError, match="T must be greater than T_crit"):
        rope_switching_time(T=Tcrit * 0.5, n=1.0, J_hz=100.0)


def test_rope_finite_efficiency_survives_j_saturation() -> None:
    # Regression: for large T*J the Appendix-B j(s) saturates to g(n)^2, so the
    # brentq bracket endpoint residual collapses to float noise. The solver used
    # to raise "f(a) and f(b) must have different signs"; it must now return the
    # unconstrained limit g(n) and the mid-pulse switch T/2.
    for n, T in ((0.8, 0.08817953747992106), (0.1, 0.40530719738064586), (1.3, 0.1014)):
        value = rope_finite_efficiency(T, n, 100.0)
        npt.assert_allclose(value, rope_g(n), atol=2e-4)
        switch = rope_switching_time(T, n, 100.0)
        npt.assert_allclose(switch, 0.5 * T, rtol=1e-6)
        rope_waveform(T, n, 100.0, 1e-5)  # must not raise
