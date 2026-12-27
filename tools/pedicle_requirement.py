"""What a landmark detector must deliver for an unbiased three-dimensional angle.

    python tools/pedicle_requirement.py --root D:/tmp/verse/dataset-verse19training

Four corners per vertebral body per view leave axial rotation undetermined, so
the three-dimensional angle built from them carries whatever bias the
unmeasured rotation imposes. Two more landmarks — the pedicles, on the frontal
view the detector is already processing — make the system determined.

This asks the question that turns that observation into a specification: given
that a detector places the pedicles with some error, and that their geometry
has to be taken from a normative table rather than measured on the patient,
how much bias is left?

Everything is run twice: on phantoms, where the answer is exact, and on VerSe,
where the axial rotation is real and measured from the segmentation.
"""

from __future__ import annotations

import argparse

import numpy as np

from vertebra_xray_core import ct as ctmod
from vertebra_xray_core import geometry as geo
from vertebra_xray_core.datasets import verse
from vertebra_xray_core.pedicles import (
    PedicleGeometry,
    normative_pedicles,
    project_pedicle_offsets,
    solve_orientation_with_pedicles,
)
from vertebra_xray_core.spine3d import (
    _measured_tilts,
    endplate_normal,
    orientation_matrix,
    solve_orientation,
)

LATERAL_SIGN = -1.0  # anterior on the image left


def residual_bias(
    theta: float,
    phi: float,
    psi: float,
    truth: PedicleGeometry,
    assumed: PedicleGeometry,
    pedicle_error_mm: float,
    rng: np.random.Generator,
) -> float:
    """Endplate-normal error left after solving with noisy, mis-sized pedicles."""
    alpha, beta = _measured_tilts(theta, phi, psi, LATERAL_SIGN)
    offsets = np.array(project_pedicle_offsets(theta, phi, psi, truth))
    if pedicle_error_mm:
        offsets = offsets + rng.normal(0.0, pedicle_error_mm, 2)
    got_theta, got_phi, _ = solve_orientation_with_pedicles(
        alpha, beta, (float(offsets[0]), float(offsets[1])), assumed
    )
    return geo.angle_between(endplate_normal(got_theta, got_phi), endplate_normal(theta, phi))


def bias_without_pedicles(theta: float, phi: float, psi: float) -> float:
    alpha, beta = _measured_tilts(theta, phi, psi, LATERAL_SIGN)
    got_theta, got_phi = solve_orientation(alpha, beta, 0.0)
    return geo.angle_between(endplate_normal(got_theta, got_phi), endplate_normal(theta, phi))


def phantom_sweep(resamples: int = 400, seed: int = 0) -> None:
    """Requirement curve over the anatomical range of orientations."""
    rng = np.random.default_rng(seed)
    pedicles = normative_pedicles("T8")

    print("\nPhantom: orientations drawn uniformly over the anatomical range")
    print("  coronal tilt +-35 deg, sagittal +-30 deg, axial rotation +-30 deg")
    print(f"  pedicle geometry exact, {resamples} draws per row\n")
    print(
        f"  {'pedicle error':>14}  {'median':>7} {'p90':>7} {'max':>7}   endplate normal error (deg)"
    )

    baseline = [
        bias_without_pedicles(rng.uniform(-35, 35), rng.uniform(-30, 30), rng.uniform(-30, 30))
        for _ in range(resamples)
    ]
    print(
        f"  {'no pedicles':>14}  {np.median(baseline):7.2f} "
        f"{np.quantile(baseline, 0.9):7.2f} {max(baseline):7.2f}   (axial rotation assumed zero)"
    )

    for error in (0.0, 0.25, 0.5, 1.0, 2.0, 3.0):
        values = []
        for _ in range(resamples):
            theta, phi, psi = (
                rng.uniform(-35, 35),
                rng.uniform(-30, 30),
                rng.uniform(-30, 30),
            )
            values.append(residual_bias(theta, phi, psi, pedicles, pedicles, error, rng))
        print(
            f"  {error:11.2f} mm  {np.median(values):7.2f} "
            f"{np.quantile(values, 0.9):7.2f} {max(values):7.2f}"
        )


def geometry_sweep(resamples: int = 400, seed: int = 1) -> None:
    """Cost of taking the pedicle geometry from a table rather than the patient."""
    rng = np.random.default_rng(seed)
    truth_base = normative_pedicles("T8")

    print("\nPhantom: pedicle geometry taken from a table, with the patient's differing")
    print("  (the table's own spread on VerSe was 12.3 to 15.4 mm in separation,")
    print("   25.0 to 29.4 mm in posterior offset, interquartile)\n")
    print(f"  {'geometry error':>14}  {'median':>7} {'p90':>7} {'max':>7}")

    for error in (0.0, 1.0, 2.0, 4.0, 6.0):
        values = []
        for _ in range(resamples):
            theta, phi, psi = (
                rng.uniform(-35, 35),
                rng.uniform(-30, 30),
                rng.uniform(-30, 30),
            )
            truth = PedicleGeometry(
                truth_base.half_separation + rng.normal(0.0, error),
                truth_base.posterior_offset + rng.normal(0.0, error),
            )
            values.append(residual_bias(theta, phi, psi, truth, truth_base, 0.0, rng))
        print(
            f"  {error:11.2f} mm  {np.median(values):7.2f} "
            f"{np.quantile(values, 0.9):7.2f} {max(values):7.2f}"
        )


def _tilt_noise(
    theta: float,
    phi: float,
    psi: float,
    chord_mm: float,
    axis: int,
    sigma_mm: float,
    rng: np.random.Generator,
    shared: float,
) -> float:
    """Tilt error a detector's landmark error puts on one measured chord.

    The chord's two endpoints are projected, displaced, and the tilt is
    remeasured; the returned value is the change, so it can be added to the
    exact tilt without having to restate the sign conventions the forward
    model uses.

    ``shared`` is the fraction of the error that both endpoints receive in
    common. A common displacement is a translation of the whole landmark set,
    which a chord cannot see at all: it cancels exactly, which is why
    independent error is the conservative assumption and the one the paper
    reports.
    """
    rotation = orientation_matrix(theta, phi, psi)
    unit = np.zeros(3)
    unit[axis] = 0.5 * chord_mm
    ends = np.array([unit, -unit]) @ rotation.T
    image = ends[:, [axis, 2]] if axis == 0 else ends[:, [1, 2]]
    clean = image[0] - image[1]
    common = rng.normal(0.0, sigma_mm * shared, 2)
    independent = rng.normal(0.0, sigma_mm * np.sqrt(max(1.0 - shared**2, 0.0)), image.shape)
    noisy = (image + independent + common)[0] - (image + independent + common)[1]
    return float(
        np.degrees(np.arctan2(noisy[1], noisy[0]) - np.arctan2(clean[1], clean[0]))
    )


def _recover_normal(
    theta: float,
    phi: float,
    psi: float,
    pedicles: PedicleGeometry,
    corner_error_mm: float,
    pedicle_error_mm: float,
    rng: np.random.Generator,
    *,
    use_pedicles: bool,
    shared: float = 0.0,
    width_mm: float = 42.0,
    depth_mm: float = 34.0,
) -> np.ndarray:
    """One vertebra's endplate normal as a detector with these errors recovers it."""
    alpha, beta = _measured_tilts(theta, phi, psi, LATERAL_SIGN)
    if corner_error_mm:
        alpha += _tilt_noise(theta, phi, psi, width_mm, 0, corner_error_mm, rng, shared)
        beta += _tilt_noise(theta, phi, psi, depth_mm, 1, corner_error_mm, rng, shared)
    if not use_pedicles:
        got_theta, got_phi = solve_orientation(alpha, beta, 0.0)
        return endplate_normal(got_theta, got_phi)
    offsets = np.array(project_pedicle_offsets(theta, phi, psi, pedicles))
    if pedicle_error_mm:
        common = rng.normal(0.0, pedicle_error_mm * shared)
        offsets = offsets + rng.normal(
            0.0, pedicle_error_mm * np.sqrt(max(1.0 - shared**2, 0.0)), 2
        ) + common
    got_theta, got_phi, _ = solve_orientation_with_pedicles(
        alpha, beta, (float(offsets[0]), float(offsets[1])), pedicles
    )
    return endplate_normal(got_theta, got_phi)


def curve_sweep(resamples: int = 400, seed: int = 3) -> None:
    """Error in the curve-level angle, with every landmark perturbed at once.

    The sweeps above perturb one landmark family at a time and report the
    error on a single vertebra's endplate normal. A reader measures an angle
    between two vertebrae, from landmarks that are all placed by the same
    imperfect detector, so this perturbs the four endplate landmarks and the
    two pedicles together and reports the error in the angle between the two
    endplates -- the quantity a curve is reported in.
    """
    rng = np.random.default_rng(seed)
    pedicles = normative_pedicles("T8")

    print("\nPhantom: error in the angle between two vertebrae's endplates")
    print("  all six landmarks per vertebra perturbed together, independently")
    print("  upper and lower vertebrae drawn over the anatomical range\n")
    print(
        f"  {'corner':>7} {'pedicle':>8}  {'no pedicles':>22}  {'with pedicles':>22}"
    )
    print(f"  {'mm':>7} {'mm':>8}  {'median':>10} {'p90':>10}  {'median':>10} {'p90':>10}")

    for corner_error, pedicle_error in (
        (0.0, 0.0),
        (0.5, 0.5),
        (1.0, 1.0),
        (2.0, 2.0),
        (2.0, 3.0),
        (4.0, 4.0),
    ):
        without, with_them = [], []
        for _ in range(resamples):
            upper = (rng.uniform(-35, 35), rng.uniform(-30, 30), rng.uniform(-30, 30))
            lower = (rng.uniform(-35, 35), rng.uniform(-30, 30), rng.uniform(-30, 30))
            truth = geo.angle_between(endplate_normal(*upper[:2]), endplate_normal(*lower[:2]))
            for store, use in ((without, False), (with_them, True)):
                normals = [
                    _recover_normal(
                        *pose,
                        pedicles,
                        corner_error,
                        pedicle_error,
                        rng,
                        use_pedicles=use,
                    )
                    for pose in (upper, lower)
                ]
                store.append(abs(geo.angle_between(*normals) - truth))
        print(
            f"  {corner_error:7.1f} {pedicle_error:8.1f}  "
            f"{np.median(without):10.2f} {np.quantile(without, 0.9):10.2f}  "
            f"{np.median(with_them):10.2f} {np.quantile(with_them, 0.9):10.2f}"
        )

    print("\n  the same at 2 mm, as the error shared by every landmark grows")
    print(f"  {'shared':>7}  {'with pedicles, median':>22} {'p90':>10}")
    for shared in (0.0, 0.5, 0.9, 1.0):
        values = []
        for _ in range(resamples):
            upper = (rng.uniform(-35, 35), rng.uniform(-30, 30), rng.uniform(-30, 30))
            lower = (rng.uniform(-35, 35), rng.uniform(-30, 30), rng.uniform(-30, 30))
            truth = geo.angle_between(endplate_normal(*upper[:2]), endplate_normal(*lower[:2]))
            normals = [
                _recover_normal(
                    *pose, pedicles, 2.0, 2.0, rng, use_pedicles=True, shared=shared
                )
                for pose in (upper, lower)
            ]
            values.append(abs(geo.angle_between(*normals) - truth))
        print(
            f"  {shared:7.1f}  {np.median(values):22.2f} {np.quantile(values, 0.9):10.2f}"
        )


def asymmetry_sweep(resamples: int = 400, seed: int = 4) -> None:
    """Pedicles that are not a mirror pair: asymmetry, hypoplasia, deformity.

    The normative table is a symmetric pair about the midline. A vertebra
    whose pedicles differ side to side puts a fixed displacement on the
    projected midpoint, which is exactly the signal rotation is read from, so
    this is the anatomical variation the method is least able to absorb and
    it is reported on its own rather than inside a Gaussian.
    """
    rng = np.random.default_rng(seed)
    table = normative_pedicles("T8")

    print("\nPhantom: pedicles asymmetric about the midline, table assumed symmetric")
    print("  asymmetry is the difference between the two half-separations\n")
    print(f"  {'asymmetry':>12}  {'median':>7} {'p90':>7} {'max':>7}")

    for asymmetry in (0.0, 1.0, 2.0, 4.0, 6.0):
        values = []
        for _ in range(resamples):
            theta, phi, psi = (
                rng.uniform(-35, 35),
                rng.uniform(-30, 30),
                rng.uniform(-30, 30),
            )
            half = 0.5 * asymmetry
            points = np.array(
                [
                    [-(table.half_separation - half), -table.posterior_offset, 0.0],
                    [+(table.half_separation + half), -table.posterior_offset, 0.0],
                ]
            )
            rotated = points @ orientation_matrix(theta, phi, psi).T
            alpha, beta = _measured_tilts(theta, phi, psi, LATERAL_SIGN)
            got_theta, got_phi, _ = solve_orientation_with_pedicles(
                alpha, beta, (float(rotated[0, 0]), float(rotated[1, 0])), table
            )
            values.append(
                geo.angle_between(
                    endplate_normal(got_theta, got_phi), endplate_normal(theta, phi)
                )
            )
        print(
            f"  {asymmetry:9.1f} mm  {np.median(values):7.2f} "
            f"{np.quantile(values, 0.9):7.2f} {max(values):7.2f}"
        )

    print("\n  and the posterior offset wrong by a fixed amount, which the table")
    print("  cannot know for a deformed or hypoplastic pedicle")
    print(f"  {'offset error':>12}  {'median':>7} {'p90':>7} {'max':>7}")
    for offset_error in (2.0, 4.0, 8.0):
        values = []
        for _ in range(resamples):
            theta, phi, psi = (
                rng.uniform(-35, 35),
                rng.uniform(-30, 30),
                rng.uniform(-30, 30),
            )
            truth = PedicleGeometry(
                table.half_separation, table.posterior_offset + offset_error
            )
            values.append(residual_bias(theta, phi, psi, truth, table, 0.0, rng))
        print(
            f"  {offset_error:9.1f} mm  {np.median(values):7.2f} "
            f"{np.quantile(values, 0.9):7.2f} {max(values):7.2f}"
        )


def verse_sweep(root: str, seed: int = 2) -> None:
    """The same question with real orientations and real pedicle geometry."""
    import nibabel

    rng = np.random.default_rng(seed)
    names = {k: v for k, v in verse.VERSE_LEVELS.items() if k != 25}

    cases = []
    for sample in verse.find_samples(root):
        try:
            canonical = nibabel.as_closest_canonical(nibabel.load(str(sample.mask_path)))
            mask = np.asarray(canonical.dataobj).astype(np.int16)
            model, measured = ctmod.model_from_segmentation(mask, canonical.affine, names)
        except (ValueError, OSError):
            continue
        cover = verse.coverage(model)
        if not (cover["spans_thoracolumbar"] and cover["contiguous"]):
            continue
        if model.meta.get("implausible"):
            continue
        by_label = {names[label]: geometry for label, geometry in measured.items()}
        for level, theta, phi, psi in zip(
            model.labels, model.theta_deg, model.phi_deg, model.psi_deg, strict=True
        ):
            geometry = by_label.get(level)
            if geometry is None or not np.isfinite(geometry.pedicle_half_separation_mm):
                continue
            cases.append(
                (
                    theta,
                    phi,
                    psi,
                    PedicleGeometry(
                        geometry.pedicle_half_separation_mm,
                        geometry.pedicle_posterior_offset_mm,
                    ),
                    normative_pedicles(level),
                )
            )

    if not cases:
        print("\nVerSe: no usable vertebrae found")
        return

    rotations = np.abs([c[2] for c in cases])
    print(f"\nVerSe: {len(cases)} vertebrae with measured pedicles from real spines")
    print(
        f"  axial rotation present: median {np.median(rotations):.1f}, "
        f"p90 {np.quantile(rotations, 0.9):.1f}, max {rotations.max():.1f} deg\n"
    )

    baseline = [bias_without_pedicles(t, p, s) for t, p, s, _, _ in cases]
    print(
        f"  {'pedicle error':>14}  {'median':>7} {'p90':>7} {'max':>7}   endplate normal error (deg)"
    )
    print(
        f"  {'no pedicles':>14}  {np.median(baseline):7.2f} "
        f"{np.quantile(baseline, 0.9):7.2f} {max(baseline):7.2f}   (axial rotation assumed zero)"
    )

    for error in (0.0, 0.25, 0.5, 1.0, 2.0):
        for assumed_from_table in (False, True):
            values = [
                residual_bias(t, p, s, truth, table if assumed_from_table else truth, error, rng)
                for t, p, s, truth, table in cases
            ]
            label = "table geometry" if assumed_from_table else "measured geometry"
            print(
                f"  {error:11.2f} mm  {np.median(values):7.2f} "
                f"{np.quantile(values, 0.9):7.2f} {max(values):7.2f}   {label}"
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", default="", help="an extracted VerSe release")
    parser.add_argument("--resamples", type=int, default=400)
    args = parser.parse_args(argv)

    phantom_sweep(args.resamples)
    geometry_sweep(args.resamples)
    asymmetry_sweep(args.resamples)
    curve_sweep(args.resamples)
    if args.root:
        verse_sweep(args.root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
