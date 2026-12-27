"""Does measuring in three dimensions move the end vertebrae?

Reviewer-facing question, and the clinically consequential one: the levels a
curve is measured between are the levels a fusion is planned around, so a
construction that silently selects a different pair matters more than a
construction that reports a different number between the same pair.

The coronal Cobb construction picks the pair of endplates whose projected
tilts are most opposed on the frontal film. The three-dimensional
construction is free to pick a different pair, because the quantity it
maximises is not the quantity the coronal construction maximises. This script
measures how often it does, over the same cohort and the same curves as
``tools/coronal_shortfall.py``.

It also reports the neutral vertebra -- the vertebra of least axial rotation
within the curve's span -- which is available here because the method returns
per-vertebra axial rotation, and which is the second level-selection decision
a surgeon makes.

Nothing here is a clinical claim. The cohort is supine computed tomography
and carries no curve above 26.2 degrees, so these counts describe what the
construction does on these spines, and are a floor for what it would do on
larger curves, not an estimate of it.
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vertebra_xray_core import cobb, cobb3d  # noqa: E402
from vertebra_xray_core.datasets import verse  # noqa: E402
from vertebra_xray_core.spine3d import Projection, SpineModel3D  # noqa: E402

__all__ = ["gather", "report"]

PA = Projection(view="pa")

#: How far from the coronal pair the three-dimensional construction is allowed
#: to look. A curve is bounded by its neighbouring turning points, so a search
#: that wandered further would be selecting a different curve, not relabelling
#: this one.
SEARCH_LEVELS = 3


def _pmc(model: SpineModel3D, upper: str, lower: str) -> float:
    return float(cobb3d.measure_between_levels(model, upper, lower).pmc_deg)


def _pair_in_plane(
    model: SpineModel3D, labels: list[str], i_up: int, i_low: int, i_apex: int, omega: float
) -> tuple[int, int]:
    """End vertebrae of this curve as the construction would pick them in the
    measurement plane ``omega``.

    This is the Cobb rule itself, not a maximisation over level pairs: the end
    vertebrae are the *most tilted* endplates on either side of the apex, a
    turning point of the tilt profile. Maximising the angle over pairs instead
    has no stopping rule -- in a kyphotic spine the three-dimensional angle
    grows with every level added, so the search simply runs to the edge of
    whatever window it is given, and reports the window rather than the spine.
    """
    normals = model.endplate_normals
    tilts = np.array(
        [float(cobb3d.projected_tilt_deg(normals[i], omega)) for i in range(len(labels))]
    )
    lo = max(0, min(i_up, i_apex) - SEARCH_LEVELS)
    hi = min(len(labels) - 1, max(i_low, i_apex) + SEARCH_LEVELS)
    above = np.arange(lo, i_apex + 1)
    below = np.arange(i_apex, hi + 1)
    if len(above) == 0 or len(below) == 0:
        return i_up, i_low
    # Which end carries the larger tilt is fixed by the curve's own convexity,
    # read off the coronal pair so that both planes are scored the same way.
    if tilts[i_up] >= tilts[i_low]:
        return int(above[np.argmax(tilts[above])]), int(below[np.argmin(tilts[below])])
    return int(above[np.argmin(tilts[above])]), int(below[np.argmax(tilts[below])])


def gather(root: str, only: str | None = None) -> list[dict]:
    """The same cohort, the same filters and the same curves as
    ``tools/coronal_shortfall.py``, so the counts here can be set beside the
    angles there without a reader having to wonder whether the populations
    match."""
    import nibabel

    from vertebra_xray_core import ct as ctmod

    names = {k: v for k, v in verse.VERSE_LEVELS.items() if k != 25}
    rows: list[dict] = []
    for sample in verse.find_samples(root):
        if only is not None and only not in sample.subject:
            continue
        try:
            canonical = nibabel.as_closest_canonical(nibabel.load(str(sample.mask_path)))
            mask = np.asarray(canonical.dataobj).astype(np.int16)
            model, _ = ctmod.model_from_segmentation(mask, canonical.affine, names)
        except (ValueError, OSError):
            continue
        cover = verse.coverage(model)
        if not (cover["spans_thoracolumbar"] and cover["contiguous"]):
            continue
        if model.meta.get("implausible"):
            continue
        labels = list(model.labels)
        for curve in cobb.cobb_angles(model.project(PA)).curves:
            if curve.upper_label not in labels or curve.lower_label not in labels:
                continue
            if curve.apex_label not in labels:
                continue
            coronal = float(curve.angle_deg)
            if not np.isfinite(coronal):
                continue
            i_up = labels.index(curve.upper_label)
            i_low = labels.index(curve.lower_label)
            i_apex = labels.index(curve.apex_label)
            normals = model.endplate_normals
            _angle, omega = cobb3d.plane_of_maximum_curvature(normals[i_up], normals[i_low])
            j_up, j_low = _pair_in_plane(model, labels, i_up, i_low, i_apex, float(omega))
            # The same construction run in the coronal plane. It must return
            # the detector's own pair; where it does not, the disagreement is
            # in this reimplementation and not in the three dimensions, so it
            # is counted and reported rather than hidden.
            c_up, c_low = _pair_in_plane(model, labels, i_up, i_low, i_apex, 0.0)
            up3, low3 = labels[j_up], labels[j_low]
            pmc3 = _pmc(model, up3, low3)
            span = labels[i_up : i_low + 1]
            psi = np.abs(np.asarray(model.psi_deg, dtype=float))
            neutral = span[int(np.argmin([psi[labels.index(level)] for level in span]))]
            rows.append(
                {
                    "subject": sample.subject,
                    "coronal_levels": f"{curve.upper_label}-{curve.lower_label}",
                    "three_d_levels": f"{up3}-{low3}",
                    "moved_upper": j_up - i_up,
                    "moved_lower": j_low - i_low,
                    "control_agrees": (c_up == i_up and c_low == i_low),
                    "omega_deg": float(omega),
                    "coronal_deg": coronal,
                    "pmc_same_pair": _pmc(model, curve.upper_label, curve.lower_label),
                    "pmc_best_pair": pmc3,
                    "neutral": neutral,
                    "neutral_is_end": neutral in (curve.upper_label, curve.lower_label),
                    "neutral_rotation_deg": float(psi[labels.index(neutral)]),
                    "apex_rotation_deg": float(psi[labels.index(curve.apex_label)]),
                }
            )
    return rows


def report(rows: list[dict]) -> None:
    n = len(rows)
    print(f"\n{n} curves from {len({r['subject'] for r in rows})} spines\n")
    if not n:
        return

    agree = sum(1 for r in rows if r["control_agrees"])
    print("control: the same construction run in the coronal plane")
    print(f"  returns the detector's own end vertebrae  {agree:4d} of {n}")
    if agree < n:
        print("  where it does not, the comparison below is reported anyway and")
        print("  the disagreement belongs to this reimplementation, not to 3-D")
    print()

    rows = [r for r in rows if r["control_agrees"]]
    n = len(rows)
    print(f"the comparison below is over the {n} curves the control agrees on\n")
    moved = [r for r in rows if r["moved_upper"] or r["moved_lower"]]
    both = [r for r in moved if r["moved_upper"] and r["moved_lower"]]
    print("end vertebrae selected by the three-dimensional construction")
    print(f"  unchanged from the coronal pair     {n - len(moved):4d} of {n}")
    print(f"  one end vertebra moved              {len(moved) - len(both):4d}")
    print(f"  both end vertebrae moved            {len(both):4d}")
    if moved:
        shift = np.abs([r["moved_upper"] for r in moved] + [r["moved_lower"] for r in moved])
        shift = shift[shift > 0]
        print(f"  when it moved, by levels: median {np.median(shift):.1f}, max {shift.max()}")
        gain = np.array([r["pmc_best_pair"] - r["pmc_same_pair"] for r in moved])
        print(
            f"  angle gained by moving, deg: median {np.median(gain):.2f}, "
            f"p90 {np.percentile(gain, 90):.2f}, max {gain.max():.2f}"
        )

    print("\nhow large the curves were where the pair moved")
    for lo, hi in ((0.0, 10.0), (10.0, 20.0), (20.0, 1e9)):
        band = [r for r in rows if lo <= r["coronal_deg"] < hi]
        if not band:
            continue
        changed = sum(1 for r in band if r["moved_upper"] or r["moved_lower"])
        label = f"{lo:.0f}-{hi:.0f} deg" if hi < 1e9 else f"{lo:.0f} deg and above"
        print(f"  {label:<18} {changed:3d} of {len(band):3d} curves")

    print("\nneutral vertebra, the least-rotated level in the curve's span")
    ends = sum(1 for r in rows if r["neutral_is_end"])
    print(f"  coincides with an end vertebra      {ends:4d} of {n}")
    rot = np.array([r["neutral_rotation_deg"] for r in rows])
    apex = np.array([r["apex_rotation_deg"] for r in rows])
    print(
        f"  its axial rotation, deg: median {np.median(rot):.2f}, p90 {np.percentile(rot, 90):.2f}"
    )
    print(
        f"  apical axial rotation, deg: median {np.median(apex):.2f}, p90 {np.percentile(apex, 90):.2f}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True, help="a VerSe release directory")
    parser.add_argument("--only", default=None, help="restrict to one subject")
    args = parser.parse_args(argv)

    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    rows = gather(args.root, args.only)
    if args.only:
        for row in rows:
            print(
                f"  {row['coronal_levels']:>10} coronal {row['coronal_deg']:5.1f} deg, "
                f"plane {row['omega_deg']:5.1f} deg from coronal, "
                f"three-dimensional pair {row['three_d_levels']:>10}, "
                f"control {'agrees' if row['control_agrees'] else 'DISAGREES'}, "
                f"neutral {row['neutral']}, "
                f"3-D angle {row['pmc_same_pair']:5.1f} -> {row['pmc_best_pair']:5.1f} deg"
            )
    report(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
