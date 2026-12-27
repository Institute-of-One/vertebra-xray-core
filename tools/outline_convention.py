"""Does the no-pedicle bias survive when the landmarks are the body's outline?

The manuscript's forward model places the frontal landmarks at the ends of the
vertebra's own lateral axis -- material points that ride with the bone. A
reader or a detector marking a radiograph instead follows the *outline* of the
body, whose extremal points slide over the surface as the vertebra turns. For
a circular endplate rim the outline does not move at all, and the measured
tilt is then exactly independent of axial rotation, so the bias the paper
reports would be an artefact of the landmark convention.

This script settles it on real anatomy. For every usable vertebra of a VerSe
release it

1. takes the superior endplate rim out of the segmentation, as the support
   function of the slab just below the endplate surface, with the pedicle
   bases cut away and the body-isolation erosion added back;
2. reports how far that rim departs from an ellipse, and its width-to-depth
   ratio, which is what decides the outline convention's rotation
   sensitivity;
3. measures, on that real rim, the endplate-normal error incurred by assuming
   no axial rotation, over the same anatomical range of orientations the
   phantom analysis sweeps, under both conventions.

Only masks and the dataset's own centroid files are read; no CT image is used
and no image or mask is reproduced anywhere.

    python tools/outline_convention.py --root D:/path/to/dataset-verse19training

VerSe must be cited three ways; see ``vertebra_xray_core.datasets.verse``.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from vertebra_xray_core.ct import (  # noqa: E402
    BODY_CORE_RADIUS_MM,
    isolate_vertebral_body,
    model_from_segmentation,
    ras_to_patient_frame,
)
from vertebra_xray_core.datasets.verse import VERSE_LEVELS, find_samples  # noqa: E402
from vertebra_xray_core.outline import (  # noqa: E402
    EllipseRim,
    alpha_corner,
    beta_corner,
    fit_rim,
)
from vertebra_xray_core.spine3d import endplate_normal, orientation_matrix  # noqa: E402

#: The anatomical range the phantom analysis sweeps, as in
#: ``tools/pedicle_requirement.py``: coronal tilt, sagittal tilt, axial rotation.
POSE_RANGE_DEG = (35.0, 30.0, 30.0)

#: Orientations drawn per vertebra. The cohort statistic is taken over
#: vertebrae, so this only has to resolve each vertebra's own median.
POSES_PER_VERTEBRA = 40

#: Harmonics kept in the rim's support function. Six resolves the rim's
#: eccentricity and its departure from an ellipse while staying smooth enough
#: in pose for the inverse to be solved; the fit residual is reported so that
#: a truncation too tight to hold the rim would show.
RIM_HARMONICS = 6


def _solve_without_rotation(measured, rim, convention):
    """Recover (theta, phi) from the two measured tilts, forcing psi = 0."""
    from scipy.optimize import least_squares

    def residual(x):
        rotation = orientation_matrix(float(x[0]), float(x[1]), 0.0)
        if convention == "corner":
            return [alpha_corner(rotation) - measured[0], beta_corner(rotation) - measured[1]]
        return [rim.alpha(rotation) - measured[0], rim.beta(rotation) - measured[1]]

    out = least_squares(residual, x0=np.array([0.0, 0.0]), xtol=1e-12, ftol=1e-12)
    return float(out.x[0]), float(out.x[1])


def _normal_error(rim, convention, rng) -> float:
    """Median endplate-normal error from assuming no axial rotation."""
    errors = []
    for _ in range(POSES_PER_VERTEBRA):
        theta = rng.uniform(-POSE_RANGE_DEG[0], POSE_RANGE_DEG[0])
        phi = rng.uniform(-POSE_RANGE_DEG[1], POSE_RANGE_DEG[1])
        psi = rng.uniform(-POSE_RANGE_DEG[2], POSE_RANGE_DEG[2])
        rotation = orientation_matrix(theta, phi, psi)
        if convention == "corner":
            measured = (alpha_corner(rotation), beta_corner(rotation))
        else:
            measured = (rim.alpha(rotation), rim.beta(rotation))
        if not np.isfinite(measured).all():
            continue
        theta_hat, phi_hat = _solve_without_rotation(measured, rim, convention)
        truth = endplate_normal(theta, phi)
        guess = endplate_normal(theta_hat, phi_hat)
        errors.append(np.degrees(np.arccos(np.clip(float(truth @ guess), -1.0, 1.0))))
    return float(np.median(errors)) if errors else float("nan")


def rims_of_scan(mask: np.ndarray, affine: np.ndarray, rejected: dict) -> list[dict]:
    """Every usable vertebra's superior endplate rim in one scan."""
    names = {label: name for label, name in VERSE_LEVELS.items() if label != 25}
    _model, geometries = model_from_segmentation(mask, affine, names)

    rows: list[dict] = []
    spacing = tuple(float(v) for v in np.linalg.norm(affine[:3, :3], axis=0))
    for label, geometry in sorted(geometries.items()):
        # Thoracic and lumbar only, which is the cohort every other result in
        # this paper is measured on. A cervical body is a different shape --
        # wide, shallow, and carrying uncinate processes that a slab beneath
        # the endplate picks up -- and including them would be reporting the
        # cervical spine's rim as though it were a scoliosis measurement.
        if not names.get(label, "").startswith(("T", "L")):
            continue
        if geometry.touches_boundary or not geometry.looks_like_a_vertebral_body:
            continue
        indices = np.argwhere(mask == label)
        if len(indices) < 200:
            continue
        low = indices.min(axis=0)
        box = np.zeros(indices.max(axis=0) + 1 - low, dtype=bool)
        box[tuple((indices - low).T)] = True
        core, eroded_by = isolate_vertebral_body(box, spacing, radius_mm=BODY_CORE_RADIUS_MM)
        if not core.any() or eroded_by <= 0.0:
            continue

        def to_patient(idx):
            world = np.hstack([idx, np.ones((len(idx), 1))]) @ affine.T
            return ras_to_patient_frame(world[:, :3])

        local_all = (to_patient(indices) - geometry.centroid) @ geometry.rotation
        local_core = (to_patient(np.argwhere(core) + low) - geometry.centroid) @ geometry.rotation

        # The endplate surface sits one erosion radius above the top of the
        # core; the top of the whole mask is the articular processes. The
        # pedicle bases are cut at the body's posterior wall, which is one
        # erosion radius behind the core's own posterior face.
        endplate_top = float(local_core[:, 2].max()) + eroded_by
        posterior_cut = float(local_core[:, 1].min()) - eroded_by

        # The slab has to be thick enough to hold several voxel layers, or it
        # samples one axial slice of a 3 mm acquisition and the rim comes out
        # as a sparse grid of stripes rather than a shape.
        coarsest = max(spacing)
        slab_mm = max(3.0, 2.5 * coarsest)
        inset_mm = max(1.0, coarsest)
        top = endplate_top - inset_mm
        keep = (local_all[:, 2] <= top) & (local_all[:, 2] >= top - slab_mm)
        keep &= local_all[:, 1] >= posterior_cut
        slab = local_all[keep][:, :2]
        if len(slab) < 80:
            rejected["slab too sparse"] += 1
            continue
        try:
            rim, how, departure, _ratio = fit_rim(slab, harmonics=RIM_HARMONICS)
        except ValueError:
            rejected["rim could not be measured at all"] += 1
            continue
        ellipse = rim if isinstance(rim, EllipseRim) else rim.fitted_ellipse()
        if not (9.0 <= ellipse.semi_lateral <= 28.0 and 7.0 <= ellipse.semi_ap <= 24.0):
            rejected["rim size implausible"] += 1
            continue
        # A thoracic or lumbar endplate is not twice as wide as it is deep.
        # A rim that measures so is an extraction failure, and dropping those
        # works against the finding rather than for it: an eccentric rim is
        # exactly the kind that carries the most rotation signal under the
        # outline convention, so every rim dropped here lowers the reported
        # outline bias.
        if not 0.75 <= ellipse.width_over_depth <= 1.8:
            rejected["rim shape implausible for a thoracolumbar body"] += 1
            continue
        if how == "ellipse":
            rejected["represented by its best-fit ellipse, not discarded"] += 1
        rows.append(
            {
                "label": label,
                "level": names.get(label, str(label)),
                "semi_lateral": ellipse.semi_lateral,
                "semi_ap": ellipse.semi_ap,
                "width_over_depth": ellipse.width_over_depth,
                "departure_pct": departure,
                "how": how,
                "fit_residual_mm": getattr(rim, "residual_mm", float("nan")),
                "body_width_mm": geometry.width_mm,
                "body_depth_mm": geometry.depth_mm,
                "rim": rim,
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True, help="a VerSe release directory")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--limit", type=int, default=0, help="stop after this many scans")
    parser.add_argument(
        "--json",
        default="",
        help="write the per-rim measurements here, for the figure script",
    )
    args = parser.parse_args(argv)

    try:
        import nibabel
    except ImportError:
        print("this needs nibabel: pip install 'vertebra-xray-core[ct]'")
        return 2

    samples = find_samples(args.root)
    if args.limit:
        samples = samples[: args.limit]
    print(f"{len(samples)} scans under {args.root}")

    rng = np.random.default_rng(args.seed)
    rows: list[dict] = []
    rejected: dict[str, int] = defaultdict(int)
    scans_used = 0
    for sample in samples:
        try:
            image = nibabel.as_closest_canonical(nibabel.load(str(sample.mask_path)))
            mask = np.asarray(image.dataobj).astype(np.int16)
            found = rims_of_scan(mask, image.affine, rejected)
        except (ValueError, MemoryError) as exc:
            print(f"  {sample.subject}: skipped ({exc})")
            continue
        if found:
            scans_used += 1
            rows.extend(found)
        print(f"  {sample.subject}: {len(found)} rims", flush=True)

    if not rows:
        print("no rims measured")
        return 1

    print(f"\n{len(rows)} endplate rims from {scans_used} scans")
    for reason, count in sorted(rejected.items()):
        print(f"  not measured, {reason}: {count}")
    print()

    def stat(values):
        v = np.asarray([x for x in values if np.isfinite(x)], dtype=float)
        return np.median(v), np.percentile(v, 10), np.percentile(v, 90), v.min(), v.max()

    wd = stat([r["width_over_depth"] for r in rows])
    dep = stat([r["departure_pct"] for r in rows])
    res = stat([r["fit_residual_mm"] for r in rows])
    print("rim shape            median      p10      p90      min      max")
    print(f"  width / depth     {wd[0]:8.3f} {wd[1]:8.3f} {wd[2]:8.3f} {wd[3]:8.3f} {wd[4]:8.3f}")
    print(
        f"  departure from an ellipse, % of mean radius "
        f"{dep[0]:6.2f} {dep[1]:7.2f} {dep[2]:7.2f} {dep[3]:7.2f} {dep[4]:7.2f}"
    )
    print(f"  support-function fit residual, mm            {res[0]:6.3f} ... {res[4]:6.3f}")

    by_how = {"support": [], "ellipse": []}
    for row in rows:
        by_how[row["how"]].append(row["width_over_depth"])
    print("\nhow each rim is represented, and whether the two groups differ in shape")
    for how, group in by_how.items():
        if group:
            print(
                f"  {how:<9} n={len(group):<4} width/depth median {np.median(group):.3f}"
                f"  p10 {np.percentile(group, 10):.3f}  p90 {np.percentile(group, 90):.3f}"
            )

    print("\nby region, width / depth of the rim (median, n)")
    for region, prefix in (("cervical", "C"), ("thoracic", "T"), ("lumbar", "L")):
        group = [r["width_over_depth"] for r in rows if r["level"].startswith(prefix)]
        if group:
            print(f"  {region:<10} {np.median(group):6.3f}  n={len(group)}")

    print("\nendplate-normal error from assuming no axial rotation, degrees")
    print("per-vertebra medians over the anatomical range, then across vertebrae")
    print(f"  {'convention':<34} {'median':>8} {'p90':>8} {'max':>8}")
    for name, convention in (
        ("corner, as the paper measures it", "corner"),
        ("outline of the real rim", "outline"),
    ):
        per_vertebra = [_normal_error(r["rim"], convention, rng) for r in rows]
        for row, value in zip(rows, per_vertebra, strict=True):
            row[f"error_{convention}"] = float(value)
        values = np.asarray([v for v in per_vertebra if np.isfinite(v)])
        print(
            f"  {name:<34} {np.median(values):>8.3f} "
            f"{np.percentile(values, 90):>8.3f} {values.max():>8.3f}"
        )
        if convention == "outline":
            circular = [
                _normal_error(EllipseRim(r["semi_lateral"], r["semi_lateral"]), "outline", rng)
                for r in rows[:40]
            ]
            circ = np.asarray([v for v in circular if np.isfinite(v)])
            print(
                f"  {'the same rims made circular':<34} {np.median(circ):>8.3f} "
                f"{np.percentile(circ, 90):>8.3f} {circ.max():>8.3f}"
            )

    print("\nhow eccentric a rim has to be before the outline convention bites")
    print(f"  {'width / depth':>14} {'median':>8} {'p90':>8}")
    for ratio in (1.0, 1.05, 1.1, 1.2, 1.3):
        rim = EllipseRim(20.0, 20.0 / ratio)
        errs = []
        for _ in range(200):
            theta = rng.uniform(-35, 35)
            phi = rng.uniform(-30, 30)
            psi = rng.uniform(-30, 30)
            rotation = orientation_matrix(theta, phi, psi)
            measured = (rim.alpha(rotation), rim.beta(rotation))
            theta_hat, phi_hat = _solve_without_rotation(measured, rim, "outline")
            truth = endplate_normal(theta, phi)
            guess = endplate_normal(theta_hat, phi_hat)
            errs.append(np.degrees(np.arccos(np.clip(float(truth @ guess), -1.0, 1.0))))
        print(f"  {ratio:>14.2f} {np.median(errs):>8.3f} {np.percentile(errs, 90):>8.3f}")

    if args.json:
        keep = (
            "label",
            "level",
            "semi_lateral",
            "semi_ap",
            "width_over_depth",
            "departure_pct",
            "how",
            "fit_residual_mm",
            "error_corner",
            "error_outline",
        )
        payload = {
            # The release's own directory name, not the path it happened to
            # be unpacked to on this machine: this file is committed, and a
            # local absolute path tells a reader nothing and is not stable.
            "release": Path(args.root).name,
            "seed": args.seed,
            "rims": [{k: row[k] for k in keep if k in row} for row in rows],
            "rejected": dict(rejected),
        }
        Path(args.json).write_text(json.dumps(payload, indent=1), encoding="utf-8")
        print(f"\nper-rim measurements written to {args.json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
