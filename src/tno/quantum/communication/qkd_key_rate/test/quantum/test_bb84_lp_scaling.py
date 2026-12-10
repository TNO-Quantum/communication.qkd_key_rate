"""Regression tests for small gains in the asymptotic BB84 linear programs.

With a vacuum decoy and dark-count probabilities around 1e-7 and below, the gains
are of the size of the solver's absolute feasibility tolerances.
"""

import math

import numpy as np
import pytest
import scipy.stats

from tno.quantum.communication.qkd_key_rate.quantum import Detector
from tno.quantum.communication.qkd_key_rate.quantum.bb84 import (  # type: ignore[attr-defined]
    BB84AsymptoticKeyRateEstimate,
    compute_gain_and_error_rate,
    lower_bound_matrix_gain,
    solve_lp,
)


def _detector(dark_count_frequency: float) -> Detector:
    return Detector(
        name="small-gains",
        efficiency_detector=0.9,
        dark_count_frequency=dark_count_frequency,
        detection_frequency=1.0e7,
        detection_window=5,
        efficiency_system=1.0,
        jitter_source=0.0,
        jitter_detector=5e-11,
        dead_time=4.5e-08,
        polarization_drift=math.asin(math.sqrt(0.01325)),
        error_detector=0.0,
    )


@pytest.mark.parametrize(
    ("dark_count_frequency", "attenuation"),
    [
        (1.0, 47.16),  # dark-count probability 1e-7: the error LP was infeasible
        (0.3, 60.0),  # dark-count probability 3e-8: the yield LP was infeasible
    ],
)
def test_asymptotic_rate_with_vacuum_decoy_and_small_gains(
    dark_count_frequency: float, attenuation: float
) -> None:
    """The rate is found and stays put for an input change of 1e-7 relative."""
    mu = [0.365, 0.1, 0.0]
    rate = BB84AsymptoticKeyRateEstimate(
        detector=_detector(dark_count_frequency), number_of_decoy=2
    ).compute_rate(mu=mu, attenuation=attenuation)
    nudged = BB84AsymptoticKeyRateEstimate(
        detector=_detector(dark_count_frequency * (1 + 1e-7)), number_of_decoy=2
    ).compute_rate(mu=mu, attenuation=attenuation)
    assert rate == pytest.approx(nudged, rel=1e-6)


@pytest.mark.parametrize("dark_count_frequency", [1.0, 1e-2, 1e-4])
@pytest.mark.parametrize("attenuation", [47.16, 65.0])
def test_solve_lp_meets_constraints_relative_to_gains(
    dark_count_frequency: float, attenuation: float
) -> None:
    """The LP solutions meet the constraints relative to the gains, not only absolutely.

    Dark-count probabilities 1e-7, 1e-9 and 1e-11.
    """
    mu = np.array([0.365, 0.1, 0.0])
    max_num_photons = max(int(scipy.stats.poisson.isf(1e-12, mu.max())), 5)
    gain, error_rate = compute_gain_and_error_rate(
        _detector(dark_count_frequency), mu, attenuation
    )
    probabilities = lower_bound_matrix_gain(max_num_photons, mu)
    tail = scipy.stats.poisson.sf(max_num_photons, mu)
    for target_single, coefficients in ((1, gain), (-1, gain * error_rate)):
        result = solve_lp(
            target_vacuum=0,
            target_single=target_single,
            mu=mu,
            program_coefficients=coefficients,
            max_num_photons=max_num_photons,
        )
        activity = probabilities @ result.x
        assert np.all(activity <= coefficients * (1 + 1e-6))
        assert np.all(activity >= coefficients - tail - coefficients * 1e-6)
