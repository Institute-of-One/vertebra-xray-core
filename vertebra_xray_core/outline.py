"""Landmark conventions: material corners against the projected outline.

The measurement this package analyses takes four landmarks per view. Where
those landmarks sit on the vertebra is a modelling choice, and it is the
choice that decides how much axial rotation matters.

``corner``
    The landmarks are fixed material points of the vertebra -- the ends of its
    own lateral and antero-posterior axes. They ride with the bone, so axial
    rotation moves their projections and the measured tilt depends on it.

``outline``
    The landmarks are the extremal points of the *projected* silhouette of the
    endplate rim. They slide over the surface as the vertebra turns. For a
    circular rim they do not move at all relative to the rim centre, and the
    measured tilt is then exactly independent of axial rotation.

Both are defensible models of what a reader or a detector marks, and they are
not the same measurement even at zero rotation. This module computes each in
closed form, for an elliptical rim and for a real rim given as a point cloud.

The real rim enters through its **support function** h(u) = max_p p·u, which
is what a silhouette sees: the extremal point of a convex body in direction u
is p(u) = h(u)·u + h'(u)·u_perp. Representing the rim this way, rather than by
picking the nearest hull vertex, is what makes the outline landmark vary
continuously with pose -- a nearest-vertex rule is piecewise constant, and an
inverse solved through it is degenerate over whole regions of pose.

Erosion enters the same way. Eroding a convex set by a ball of radius r
subtracts exactly r from its support function, so a rim measured on a body
core that was eroded by r is restored by adding r back.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "EllipseRim",
    "SupportRim",
    "alpha_corner",
    "beta_corner",
    "fit_rim",
    "fit_support_rim",
    "support_rim_from_points",
]


def alpha_corner(rotation: np.ndarray) -> float:
    """Frontal tilt of the chord joining the two lateral material points.

    The chord is the vertebra's own lateral axis, so the tilt does not depend
    on the body's size.
    """
    d = np.asarray(rotation) @ np.array([1.0, 0.0, 0.0])
    return float(np.degrees(np.arctan2(d[2], d[0])))


def beta_corner(rotation: np.ndarray) -> float:
    """Lateral-view tilt of the chord joining the antero-posterior points."""
    d = np.asarray(rotation) @ np.array([0.0, 1.0, 0.0])
    return float(np.degrees(np.arctan2(d[2], d[1])))


def _tilt_from_support(
    rotation: np.ndarray, rim: "SupportRim | EllipseRim", beam: str
) -> float:
    """Tilt of the chord between the rim's two extremal projected points.

    ``beam`` is the axis the x-rays run along: ``"y"`` for the frontal view
    (anterior to posterior) and ``"x"`` for the lateral view. The image
    abscissa and ordinate are then rows of the rotation matrix, and the rim
    lives in the vertebra's own transverse plane, so only the first two
    columns of those rows act on it.
    """
    rotation = np.asarray(rotation, dtype=float)
    row_abscissa = 0 if beam == "y" else 1
    u = rotation[row_abscissa, :2]
    v = rotation[2, :2]
    norm = float(np.hypot(*u))
    if norm < 1e-12:  # the rim is seen edge-on; no chord to measure
        return float("nan")
    direction = u / norm
    forward = rim.support_point(direction)
    backward = rim.support_point(-direction)
    chord = forward - backward
    return float(np.degrees(np.arctan2(float(chord @ v), float(chord @ u))))


@dataclass(frozen=True)
class EllipseRim:
    """An endplate rim modelled as an ellipse in the vertebra's own frame.

    ``semi_lateral`` is the half-width along the vertebra's lateral axis and
    ``semi_ap`` the half-depth along its antero-posterior axis.
    """

    semi_lateral: float
    semi_ap: float

    @property
    def width_over_depth(self) -> float:
        return float(self.semi_lateral / self.semi_ap)

    def support(self, direction: np.ndarray) -> float:
        a, b = self.semi_lateral, self.semi_ap
        ux, uy = np.asarray(direction, dtype=float)
        return float(np.hypot(a * ux, b * uy))

    def support_point(self, direction: np.ndarray) -> np.ndarray:
        """The rim point extremal in ``direction``.

        For the ellipse this is available in closed form: the point is
        (a^2 u_x, b^2 u_y) / h(u).
        """
        a, b = self.semi_lateral, self.semi_ap
        ux, uy = np.asarray(direction, dtype=float)
        h = np.hypot(a * ux, b * uy)
        return np.array([a * a * ux, b * b * uy]) / h

    def alpha(self, rotation: np.ndarray) -> float:
        """Frontal tilt under the outline convention."""
        return _tilt_from_support(rotation, self, beam="y")

    def beta(self, rotation: np.ndarray) -> float:
        """Lateral-view tilt under the outline convention."""
        return _tilt_from_support(rotation, self, beam="x")


@dataclass(frozen=True)
class SupportRim:
    """A real endplate rim, held as a Fourier series of its support function.

    ``coefficients`` are ``(a0, a1, b1, ..., aN, bN)`` of
    h(phi) = a0 + sum_k a_k cos(k phi) + b_k sin(k phi), with phi measured in
    the vertebra's own transverse plane from its lateral axis towards its
    anterior axis. Truncating the series is what makes the outline landmark
    smooth in pose: the support function of a voxelised point cloud is a
    maximum of sinusoids, which has a kink wherever the extremal voxel
    changes.
    """

    coefficients: np.ndarray
    residual_mm: float
    centre: np.ndarray
    departure_percent: float = float("nan")
    semi_lateral: float = float("nan")
    semi_ap: float = float("nan")

    @property
    def harmonics(self) -> int:
        return (len(self.coefficients) - 1) // 2

    def is_convex(self, margin: float = 0.0) -> bool:
        """Whether the series describes a convex curve.

        A support function belongs to a convex set exactly when h + h'' >= 0.
        A truncated series fitted to a rim with a flat posterior wall can
        violate this, and where it does the support point leaves the rim
        altogether -- it was visible as a loop drawn outside the body.
        """
        phi = np.linspace(0.0, 2.0 * np.pi, 1441)[:-1]
        c = self.coefficients
        value = np.full(phi.shape, c[0], dtype=float)
        for k in range(1, self.harmonics + 1):
            ak, bk = c[2 * k - 1], c[2 * k]
            value = value + (1.0 - k * k) * (ak * np.cos(k * phi) + bk * np.sin(k * phi))
        return bool(value.min() > margin * c[0])

    def _series(self, phi: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        """``(h, dh/dphi)`` at ``phi``."""
        phi = np.asarray(phi, dtype=float)
        c = self.coefficients
        h = np.full(phi.shape, c[0], dtype=float)
        dh = np.zeros(phi.shape, dtype=float)
        for k in range(1, self.harmonics + 1):
            ak, bk = c[2 * k - 1], c[2 * k]
            h = h + ak * np.cos(k * phi) + bk * np.sin(k * phi)
            dh = dh + k * (-ak * np.sin(k * phi) + bk * np.cos(k * phi))
        return h, dh

    def support(self, direction: np.ndarray) -> float:
        ux, uy = np.asarray(direction, dtype=float)
        h, _ = self._series(np.arctan2(uy, ux))
        return float(h)

    def support_point(self, direction: np.ndarray) -> np.ndarray:
        """The rim point extremal in ``direction``.

        For a convex body whose support function is differentiable, the
        extremal point is h(u) u + h'(u) u_perp. The derivative term is the
        one a nearest-vertex rule throws away, and it is why that rule jumps.
        """
        ux, uy = np.asarray(direction, dtype=float)
        phi = float(np.arctan2(uy, ux))
        h, dh = self._series(phi)
        u = np.array([np.cos(phi), np.sin(phi)])
        u_perp = np.array([-np.sin(phi), np.cos(phi)])
        return float(h) * u + float(dh) * u_perp

    def alpha(self, rotation: np.ndarray) -> float:
        return _tilt_from_support(rotation, self, beam="y")

    def beta(self, rotation: np.ndarray) -> float:
        return _tilt_from_support(rotation, self, beam="x")

    def fitted_ellipse(self) -> EllipseRim:
        """The ellipse whose support function best matches this rim.

        Fitted to the measured support function rather than to the smoothed
        series, so that neither the ellipse nor the departure from it depends
        on how much smoothing the series needed.
        """
        if np.isfinite(self.semi_lateral) and np.isfinite(self.semi_ap):
            return EllipseRim(self.semi_lateral, self.semi_ap)
        phi = np.linspace(0.0, 2.0 * np.pi, 721)[:-1]
        h, _ = self._series(phi)
        return _ellipse_from_support(phi, h)

    def ellipse_departure_percent(self) -> float:
        """RMS gap between the measured support function and the best
        ellipse's, as a percentage of the rim's mean support radius."""
        if np.isfinite(self.departure_percent):
            return self.departure_percent
        phi = np.linspace(0.0, 2.0 * np.pi, 721)[:-1]
        h, _ = self._series(phi)
        return _departure_percent(phi, h, self.fitted_ellipse())


def _raw_support(
    points_xy: np.ndarray, *, grow_mm: float = 0.0, samples: int = 360
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(phi, h, centre)`` -- the measured support function of a point cloud.

    The centre is removed first, because a support function is taken about an
    origin and the chord the measurement uses runs between two extremal
    points, not through the origin; keeping the rim centred makes the harmonic
    fit well conditioned and leaves the chord unchanged.
    """
    points = np.asarray(points_xy, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("points_xy must be (n, 2)")
    if len(points) < 8:
        raise ValueError(f"{len(points)} points is too few to fit a rim")
    centre = points.mean(axis=0)
    phi = np.linspace(0.0, 2.0 * np.pi, samples, endpoint=False)
    directions = np.stack([np.cos(phi), np.sin(phi)], axis=1)
    h = ((points - centre) @ directions.T).max(axis=0) + grow_mm
    return phi, h, centre


def _ellipse_from_support(phi: np.ndarray, h: np.ndarray) -> EllipseRim:
    """Least-squares ellipse through a measured support function.

    h(u)^2 = a^2 u_x^2 + b^2 u_y^2 for an ellipse, which is linear in
    (a^2, b^2), so the fit is a two-column least squares.
    """
    design = np.stack([np.cos(phi) ** 2, np.sin(phi) ** 2], axis=1)
    squares, *_ = np.linalg.lstsq(design, h**2, rcond=None)
    return EllipseRim(
        float(np.sqrt(max(float(squares[0]), 1e-12))),
        float(np.sqrt(max(float(squares[1]), 1e-12))),
    )


def _departure_percent(phi: np.ndarray, h: np.ndarray, ellipse: EllipseRim) -> float:
    fitted = np.hypot(ellipse.semi_lateral * np.cos(phi), ellipse.semi_ap * np.sin(phi))
    return float(100.0 * np.sqrt(np.mean((h - fitted) ** 2)) / np.mean(h))


def fit_support_rim(
    points_xy: np.ndarray,
    *,
    grow_mm: float = 0.0,
    harmonics: int = 6,
    samples: int = 360,
) -> SupportRim:
    """Fit the support function of a point cloud's convex outline.

    ``points_xy`` are the rim's points in the vertebra's own transverse plane,
    in millimetres. ``grow_mm`` is added to the support function, which undoes
    an erosion of that radius exactly for a convex set.

    The centre is removed first, because a support function is taken about an
    origin and the chord the measurement uses runs between two extremal
    points, not through the origin; keeping the rim centred makes the harmonic
    fit well conditioned and leaves the chord unchanged.
    """
    phi, h, centre = _raw_support(points_xy, grow_mm=grow_mm, samples=samples)
    ellipse = _ellipse_from_support(phi, h)
    departure = _departure_percent(phi, h, ellipse)

    # Take the richest series that still describes a convex curve. A rim with
    # a flat posterior wall drags a high-order fit outside the convex cone,
    # and where h + h'' < 0 the support point leaves the rim: it draws a loop
    # outside the body and puts the landmark somewhere the silhouette never
    # goes. Dropping harmonics until the fit is convex is the cheapest honest
    # repair, and the order used is reported.
    best: SupportRim | None = None
    for order in range(harmonics, 1, -1):
        columns = [np.ones_like(phi)]
        for k in range(1, order + 1):
            columns.append(np.cos(k * phi))
            columns.append(np.sin(k * phi))
        design = np.stack(columns, axis=1)
        coefficients, *_ = np.linalg.lstsq(design, h, rcond=None)
        residual = float(np.sqrt(np.mean((design @ coefficients - h) ** 2)))
        candidate = SupportRim(
            np.asarray(coefficients, dtype=float),
            residual,
            centre,
            departure,
            ellipse.semi_lateral,
            ellipse.semi_ap,
        )
        if candidate.is_convex(margin=0.01):
            return candidate
        best = best or candidate
    assert best is not None
    raise ValueError("no convex support-function fit; the rim is not usable")


def fit_rim(
    points_xy: np.ndarray,
    *,
    grow_mm: float = 0.0,
    harmonics: int = 6,
    samples: int = 360,
    max_residual_mm: float = 1.5,
) -> tuple[SupportRim | EllipseRim, str, float, float]:
    """Represent a rim as richly as its own measurement supports.

    Returns ``(rim, how, departure_percent, width_over_depth)``. ``how`` is
    ``"support"`` when a convex harmonic fit held the rim to within
    ``max_residual_mm``, and ``"ellipse"`` when it did not and the rim is
    represented by its best-fit ellipse instead.

    Falling back is preferred to discarding the rim. Discarding would remove
    whole shapes from the sample and the direction of that bias is unknown;
    the ellipse, by contrast, is the smoothest shape consistent with the
    measured support function, and a smoother rim carries *less* rotation
    signal, so the fallback can only understate the effect being measured.
    The departure from an ellipse is computed from the measured support
    function either way, so it never depends on which branch was taken.
    """
    phi, h, _centre = _raw_support(points_xy, grow_mm=grow_mm, samples=samples)
    ellipse = _ellipse_from_support(phi, h)
    departure = _departure_percent(phi, h, ellipse)
    try:
        rim = fit_support_rim(
            points_xy, grow_mm=grow_mm, harmonics=harmonics, samples=samples
        )
    except ValueError:
        return ellipse, "ellipse", departure, ellipse.width_over_depth
    if rim.residual_mm > max_residual_mm:
        return ellipse, "ellipse", departure, ellipse.width_over_depth
    return rim, "support", departure, ellipse.width_over_depth


def support_rim_from_points(
    body_points_patient: np.ndarray,
    centroid: np.ndarray,
    rotation: np.ndarray,
    *,
    endplate_top_mm: float,
    slab_mm: float = 3.0,
    inset_mm: float = 1.0,
    posterior_cut_mm: float | None = None,
    grow_mm: float = 0.0,
    harmonics: int = 6,
) -> SupportRim:
    """Take the superior endplate rim out of a vertebra's voxel points.

    ``body_points_patient`` are points in the patient frame; they are brought
    into the vertebra's own frame, a slab just below the endplate surface is
    taken, and its outline is fitted.

    ``endplate_top_mm`` is where the endplate surface sits on the vertebra's
    own vertical axis. It is passed in rather than taken as the maximum of the
    points, because the maximum of a whole vertebra's mask is the top of its
    articular processes, which stand above the endplate.

    ``posterior_cut_mm`` discards everything behind it, which is how the
    pedicle bases are kept out of the rim; they attach at the upper body and
    would otherwise sit exactly where the posterior margin is measured.
    """
    points = np.asarray(body_points_patient, dtype=float)
    local = (points - np.asarray(centroid, dtype=float)) @ np.asarray(rotation, dtype=float)
    top = endplate_top_mm - inset_mm
    keep = (local[:, 2] <= top) & (local[:, 2] >= top - slab_mm)
    if posterior_cut_mm is not None:
        keep &= local[:, 1] >= posterior_cut_mm
    return fit_support_rim(local[keep][:, :2], grow_mm=grow_mm, harmonics=harmonics)
