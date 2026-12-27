"""Draw the coronal projection of one VerSe scan with the measured curve on it.

The dataset's own preview is sagittal, so it cannot show a coronal curve. A
number of 39 deg from a screening script is a hypothesis until the projection
it was measured in has been looked at: the failure modes that matter here --
a merged mask, a mislabelled level, a curve detected across a gap -- are all
visible in this picture and invisible in the number.

    python draw_candidate.py <mask.nii.gz> <upper> <lower> [<upper2> <lower2>] --out fig.png
"""

from __future__ import annotations

import argparse
import io
import sys

import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel  # noqa: E402

from vertebra_xray_core import cobb, cobb3d  # noqa: E402
from vertebra_xray_core import ct as ctmod  # noqa: E402
from vertebra_xray_core.datasets import verse  # noqa: E402
from vertebra_xray_core.spine3d import Projection, rot_x, rot_y, rot_z  # noqa: E402

PA = Projection(view="pa")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mask")
    parser.add_argument("curves", nargs="+", help="pairs of level names, e.g. T4 T10 T10 L3")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    pairs = [(args.curves[i], args.curves[i + 1]) for i in range(0, len(args.curves) - 1, 2)]

    names = {k: v for k, v in verse.VERSE_LEVELS.items() if k != 25}
    canonical = nibabel.as_closest_canonical(nibabel.load(args.mask))
    mask = np.asarray(canonical.dataobj).astype(np.int16)
    affine = np.asarray(canonical.affine, dtype=float)
    model, _ = ctmod.model_from_segmentation(mask, affine, names)

    print(f"levels: {' '.join(model.labels)}")
    cover = verse.coverage(model)
    print(f"coverage: {cover}")
    print(f"flagged:  {model.meta.get('implausible')}")

    # Every labelled voxel, in the patient frame, projected on the coronal plane.
    indices = np.argwhere(mask > 0)
    step = max(1, len(indices) // 400_000)
    world = np.hstack([indices[::step], np.ones((len(indices[::step]), 1))]) @ affine.T
    points = ctmod.ras_to_patient_frame(world[:, :3])

    fig, ax = plt.subplots(figsize=(5.2, 8.0))
    ax.scatter(points[:, 0], points[:, 2], s=0.4, c="0.78", linewidths=0, rasterized=True)

    labels = list(model.labels)
    for name in labels:
        i = labels.index(name)
        rotation = rot_y(model.theta_deg[i]) @ rot_x(model.phi_deg[i]) @ rot_z(model.psi_deg[i])
        lateral = rotation @ np.array([1.0, 0.0, 0.0])
        half = 0.5 * model.width_mm[i]
        centre = model.centroids[i]
        ends = np.array([centre - half * lateral, centre + half * lateral])
        on_curve = any(name in pair for pair in pairs)
        ax.plot(
            ends[:, 0],
            ends[:, 2],
            color="#b2182b" if on_curve else "#2166ac",
            lw=2.2 if on_curve else 1.0,
        )
        ax.annotate(
            name,
            (centre[0] + half + 3, centre[2]),
            fontsize=7,
            va="center",
            color="#b2182b" if on_curve else "0.35",
        )

    caption = []
    for upper, lower in pairs:
        measured = cobb3d.measure_between_levels(model, upper, lower)
        caption.append(
            f"{upper}-{lower}: coronal {measured.coronal_deg:.2f}, "
            f"3-D max {measured.pmc_deg:.2f}, plane {measured.pmc_from_coronal_deg:+.1f}"
        )
        print(caption[-1])

    detected = cobb.cobb_angles(model.project(PA)).curves
    print("\ndetected structural curves on the coronal projection:")
    for c in detected:
        print(f"  {c.upper_label}-{c.lower_label}  apex {c.apex_label}  {c.angle_deg:.2f}")

    ax.set_aspect("equal")
    ax.set_xlabel("patient left  (mm)")
    ax.set_ylabel("superior  (mm)")
    ax.set_title("\n".join(caption), fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out, dpi=170)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
