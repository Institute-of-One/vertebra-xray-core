"""The two landmark conventions, and the support-function rim.

Reviewer B's objection to the first submission was that the paper's landmarks
are material corners of a box while a reader marks the body's outline. These
tests pin the geometry that answers it.
"""

from __future__ import annotations

import numpy as np
import pytest

from vertebra_xray_core.outline import (
    EllipseRim,
    alpha_corner,
    beta_corner,
    fit_support_rim,
    support_rim_from_points,
)
from vertebra_xray_core.spine3d import orientation_matrix


def _sampled_ellipse(a: float, b: float, n: int = 4001) -> np.ndarray:
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.stack([a * np.cos(t), b * np.sin(t)], axis=1)


def _tilt_by_brute_force(rotation: np.ndarray, rim_xy: np.ndarray, beam: str) -> float:
    """The chord tilt found by projecting every rim point and taking extremes."""
    points = np.hstack([rim_xy, np.zeros((len(rim_xy), 1))]) @ rotation.T
    abscissa = 0 if beam == "y" else 1
    lo = int(np.argmin(points[:, abscissa]))
    hi = int(np.argmax(points[:, abscissa]))
    d = points[hi] - points[lo]
    return float(np.degrees(np.arctan2(d[2], d[abscissa])))


def test_the_closed_form_matches_a_brute_force_sweep_of_the_rim() -> None:
    rng = np.random.default_rng(20261227)
    worst = 0.0
    for _ in range(20):
        theta, phi, psi = rng.uniform(-35, 35), rng.uniform(-25, 25), rng.uniform(-30, 30)
        a, b = rng.uniform(12.0, 25.0), rng.uniform(12.0, 25.0)
        rotation = orientation_matrix(theta, phi, psi)
        rim = EllipseRim(a, b)
        # The residual here is the sampling step of the brute-force sweep, not
        # an error in the closed form: it falls by a factor of ten when the
        # rim is sampled ten times more finely.
        points = _sampled_ellipse(a, b, 80_001)
        worst = max(worst, abs(rim.alpha(rotation) - _tilt_by_brute_force(rotation, points, "y")))
        worst = max(worst, abs(rim.beta(rotation) - _tilt_by_brute_force(rotation, points, "x")))
    assert worst < 0.01, f"closed form and sampled rim disagree by {worst:.4f} deg"


def test_a_circular_rim_makes_the_outline_tilt_independent_of_axial_rotation() -> None:
    """This is reviewer B's point, and it is exactly true, not approximately."""
    rim = EllipseRim(20.0, 20.0)
    rng = np.random.default_rng(7)
    for _ in range(25):
        theta, phi = rng.uniform(-35, 35), rng.uniform(-25, 25)
        values = [rim.alpha(orientation_matrix(theta, phi, float(p))) for p in range(-30, 31, 5)]
        assert max(values) - min(values) < 1e-9
        values = [rim.beta(orientation_matrix(theta, phi, float(p))) for p in range(-30, 31, 5)]
        assert max(values) - min(values) < 1e-9


def test_an_eccentric_rim_still_moves_with_axial_rotation() -> None:
    rim = EllipseRim(20.0, 20.0 / 1.3)
    values = [rim.alpha(orientation_matrix(20.0, 10.0, float(p))) for p in (0, 10, 20, 30)]
    assert max(values) - min(values) > 1.5


def test_the_two_conventions_differ_even_without_axial_rotation() -> None:
    """A convention change is not a rotation correction; it moves the zero."""
    rotation = orientation_matrix(20.0, 10.0, 0.0)
    assert abs(EllipseRim(20.0, 20.0).alpha(rotation) - alpha_corner(rotation)) > 0.3


def test_the_corner_convention_is_the_vertebras_own_axis() -> None:
    rotation = orientation_matrix(0.0, 0.0, 25.0)
    assert alpha_corner(rotation) == pytest.approx(0.0, abs=1e-9)
    assert beta_corner(rotation) == pytest.approx(0.0, abs=1e-9)


def test_a_fitted_support_rim_recovers_the_ellipse_it_came_from() -> None:
    rim = fit_support_rim(_sampled_ellipse(21.0, 15.0, 2000), harmonics=6)
    fitted = rim.fitted_ellipse()
    assert fitted.semi_lateral == pytest.approx(21.0, abs=0.15)
    assert fitted.semi_ap == pytest.approx(15.0, abs=0.15)
    assert rim.ellipse_departure_percent() < 1.0


def test_a_fitted_support_rim_reproduces_the_closed_form_tilts() -> None:
    a, b = 21.0, 16.0
    rim = fit_support_rim(_sampled_ellipse(a, b, 2000), harmonics=8)
    exact = EllipseRim(a, b)
    worst = 0.0
    for psi in (-30.0, -10.0, 0.0, 10.0, 30.0):
        rotation = orientation_matrix(18.0, 8.0, psi)
        worst = max(worst, abs(rim.alpha(rotation) - exact.alpha(rotation)))
    assert worst < 0.2, f"support-function rim differs from the ellipse by {worst:.3f} deg"


def test_growing_the_support_function_undoes_an_erosion() -> None:
    """Eroding a convex set by r subtracts r from its support function."""
    a, b, r = 20.0, 15.0, 6.0
    eroded = fit_support_rim(_sampled_ellipse(a - r, b - r, 2000), grow_mm=r, harmonics=6)
    fitted = eroded.fitted_ellipse()
    assert fitted.semi_lateral == pytest.approx(a, abs=0.2)
    assert fitted.semi_ap == pytest.approx(b, abs=0.2)


def test_a_square_rim_is_not_mistaken_for_an_ellipse() -> None:
    side = np.linspace(-15.0, 15.0, 200)
    edges = [
        np.stack([side, np.full_like(side, 15.0)], axis=1),
        np.stack([side, np.full_like(side, -15.0)], axis=1),
        np.stack([np.full_like(side, 15.0), side], axis=1),
        np.stack([np.full_like(side, -15.0), side], axis=1),
    ]
    rim = fit_support_rim(np.vstack(edges), harmonics=8)
    assert rim.ellipse_departure_percent() > 3.0


def test_the_slab_extraction_keeps_the_endplate_and_drops_what_is_behind_it() -> None:
    """A synthetic vertebra: an elliptical body with a lump behind it."""
    rng = np.random.default_rng(3)
    body = rng.uniform(-1.0, 1.0, size=(6000, 3))
    keep = (body[:, 0] ** 2 / 1.0 + body[:, 1] ** 2 / 1.0) <= 1.0
    body = body[keep] * np.array([20.0, 15.0, 12.0])
    lump = rng.uniform(-1.0, 1.0, size=(2000, 3)) * np.array([6.0, 4.0, 4.0]) + np.array(
        [0.0, -19.0, 8.0]
    )
    points = np.vstack([body, lump])
    rim = support_rim_from_points(
        points,
        centroid=np.zeros(3),
        rotation=np.eye(3),
        endplate_top_mm=12.0,
        slab_mm=4.0,
        inset_mm=1.0,
        posterior_cut_mm=-15.5,
    )
    fitted = rim.fitted_ellipse()
    # The lump reaches to y = -23 and must not appear in the depth.
    assert fitted.semi_ap < 16.5
    assert fitted.semi_lateral > 5.0
