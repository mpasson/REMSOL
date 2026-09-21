"""Literature-backed stress tests for the untuned adaptive complex solver.

Every call in this module deliberately omits ``re_range`` and ``im_range``.
The reference values come either from published mode tables or from an
independent scalar characteristic-matrix calculation using the radiation
conditions of the cited papers.

References
----------
Hu and Menyuk, "Understanding leaky modes: slab waveguide revisited,"
Advances in Optics and Photonics 1, 58-106 (2009), Eq. (42).
https://doi.org/10.1364/AOP.1.000058

Khalil et al., "Leaky mode analysis using complex infinite elements,"
Optical and Quantum Electronics 56, 106 (2024), Table 1.
https://doi.org/10.1007/s11082-023-05640-9

The latter table compares several independent methods against the original
ARROW benchmark of Anemogiannis, Glytsis, and Gaylord, JLT 17, 929 (1999).
https://doi.org/10.1109/50.762914
"""

import math

import pytest

import remsol as rs


def _assert_contains(
    actual: list[tuple[float, float]],
    expected: complex,
    *,
    abs_tol: float = 2e-7,
) -> None:
    """Assert that a complex reference mode occurs in an unordered mode list."""
    errors = [abs(complex(re, im) - expected) for re, im in actual]
    assert errors and min(errors) < abs_tol, (
        f"Expected mode {expected!r} within {abs_tol:g}; got {actual}"
    )


def make_w_guide() -> rs.MultiLayer:
    """Return the symmetric W-guide from Hu and Menyuk, Eq. (42)."""
    n_outer = 1.45
    n_barrier = 0.96 * n_outer
    # The paper specifies k0*a*sqrt(n0**2 - n1**2) = 1 and b/a = 5.
    # Set lambda=1 um; the result is scale invariant for nondispersive indices.
    half_core = 1.0 / (2.0 * math.pi * math.sqrt(n_outer**2 - n_barrier**2))
    half_stack = 5.0 * half_core
    ml = rs.MultiLayer(
        [
            rs.Layer(n_outer, 1.0),
            rs.Layer(n_barrier, half_stack - half_core),
            rs.Layer(n_outer, 2.0 * half_core),
            rs.Layer(n_barrier, half_stack - half_core),
            rs.Layer(n_outer, 1.0),
        ]
    )
    ml.set_left_boundary(rs.BoundaryCondition.Outgoing)
    ml.set_right_boundary(rs.BoundaryCondition.Outgoing)
    return ml


def make_arrow() -> rs.MultiLayer:
    """Return the asymmetric ARROW used in Khalil et al., Table 1."""
    wavelength = 0.6328
    ml = rs.MultiLayer(
        [
            rs.Layer(1.0, 1.0),
            rs.Layer(1.46, 6.3 * wavelength),
            rs.Layer(2.3, 0.142 * wavelength),
            rs.Layer(1.46, 3.15 * wavelength),
            rs.Layer(3.85, 1.0),
        ]
    )
    ml.set_right_boundary(rs.BoundaryCondition.Outgoing)
    return ml


def make_coupled_core_qnm() -> rs.MultiLayer:
    """Return a high-contrast, asymmetric, coupled-core QNM stack."""
    ml = rs.MultiLayer(
        [
            rs.Layer(1.0, 1.0),
            rs.Layer(2.2, 0.25),
            rs.Layer(1.45, 0.18),
            rs.Layer(2.0, 0.35),
            rs.Layer(1.0, 0.8),
            rs.Layer(2.4, 1.0),
        ]
    )
    ml.set_left_boundary(rs.BoundaryCondition.Outgoing)
    ml.set_right_boundary(rs.BoundaryCondition.Outgoing)
    return ml


def test_hu_menyuk_w_guide_weak_qnm_without_ranges() -> None:
    """A branch-cut-adjacent W-guide pole is recovered from paper parameters."""
    modes = make_w_guide().all_complex_neff(2.0 * math.pi, rs.Polarization.TE)
    # The paper uses the conjugate propagation convention and reports
    # 1.4185997 + 1.577e-4j. Its Eq. (42) polished in REMSOL's convention gives:
    _assert_contains(modes, 1.41859948675078 - 1.57774622782e-4j, abs_tol=3e-7)


def test_arrow_ultraweak_mode_without_ranges() -> None:
    """The adaptive search reaches the published 5e-8 leakage scale."""
    omega = 2.0 * math.pi / 0.6328
    modes = make_arrow().all_complex_neff(omega, rs.Polarization.TE)
    # Khalil et al. use the conjugate longitudinal propagation convention.
    _assert_contains(modes, 1.45794126470956 + 5.41892116e-8j, abs_tol=2e-8)
    # A physical-sheet real-axis probe formerly leaked into the outgoing result.
    assert not any(abs(re - 1.80267286817) < 1e-7 and abs(im) < 1e-12 for re, im in modes)


def test_arrow_close_and_strong_modes_without_ranges() -> None:
    """One call finds close roots and roots spanning over two leakage decades."""
    omega = 2.0 * math.pi / 0.6328
    modes = make_arrow().all_complex_neff(omega, rs.Polarization.TE)
    for expected in (
        1.45191917406498 + 5.28706811638e-5j,
        1.45117405508560 + 1.92035341271e-4j,
        1.37899832615061 + 1.72630513314e-3j,
        1.10699618552888 + 7.46941841886e-3j,
    ):
        _assert_contains(modes, expected)


@pytest.mark.parametrize(
    ("gap", "expected"),
    [
        (0.05, 1.58296243624 - 0.31063678872j),
        (0.10, 1.53291322067 - 0.17527090646j),
    ],
)
def test_strong_qnm_extends_beyond_old_default_depth(
    gap: float, expected: complex
) -> None:
    """Low-Q roots beyond the former |Im(neff)|=0.15 ceiling are found."""
    ml = rs.MultiLayer(
        [
            rs.Layer(1.0, 1.0),
            rs.Layer(2.0, 0.6),
            rs.Layer(1.0, gap),
            rs.Layer(2.2, 1.0),
        ]
    )
    ml.set_left_boundary(rs.BoundaryCondition.Outgoing)
    ml.set_right_boundary(rs.BoundaryCondition.Outgoing)
    result = ml.complex_neff(2.0 * math.pi / 1.55, rs.Polarization.TE)
    assert result is not None
    assert complex(*result) == pytest.approx(expected, abs=2e-7)


@pytest.mark.parametrize(
    ("polarization", "expected_modes"),
    [
        (
            rs.Polarization.TE,
            (1.65060661665662 - 4.35827559e-5j, 0.645718174397016 - 0.139832337013j),
        ),
        (
            rs.Polarization.TM,
            (1.55145032413357 - 2.23146621e-5j, 0.980987632144408 - 0.076235368310j),
        ),
    ],
)
def test_coupled_core_qnm_completeness_for_both_polarizations(
    polarization: rs.Polarization, expected_modes: tuple[complex, complex]
) -> None:
    """A general multilayer returns both independently calculated TE/TM poles."""
    omega = 2.0 * math.pi / 1.55
    modes = make_coupled_core_qnm().all_complex_neff(omega, polarization)
    for expected in expected_modes:
        _assert_contains(modes, expected)
