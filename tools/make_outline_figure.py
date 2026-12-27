"""Figure: does the bias survive when the landmark is the body's outline?

Three panels, answering the objection that a reader marks the outline of the
projected body rather than the vertebra's own material corners, and that a
round endplate's outline does not move when the vertebra turns.

(a) an elliptical rim seen from the front at no rotation and at 30 deg of
    axial rotation, with both landmark conventions marked. The corner pair
    rides with the bone; the outline pair slides over the surface.
(b) the frontal tilt each convention reports as axial rotation is swept,
    for a circular rim and for rims of increasing width-to-depth ratio. A
    circular rim reports a constant tilt: under that convention the
    unmeasured rotation costs nothing.
(c) the cohort. Every measurable endplate rim in the release, plotted as its
    departure from the best-fit ellipse against its width-to-depth ratio,
    with the error each rim gives under the outline convention as colour.
    Real rims cluster near a circle and still carry rotation signal, because
    they are not ellipses.

Panel (c) needs the per-rim file written by ``tools/outline_convention.py
--json``; without it the panel is left out and the rest is drawn. No image or
mask from any release is reproduced here: panel (c) plots measurements only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vertebra_xray_core.outline import EllipseRim, alpha_corner  # noqa: E402
from vertebra_xray_core.spine3d import orientation_matrix  # noqa: E402

THETA_DEG = 20.0
PHI_DEG = 10.0


def _rim_outline(rim: EllipseRim, rotation: np.ndarray, samples: int = 721) -> np.ndarray:
    """The rotated rim as it projects onto the frontal detector."""
    t = np.linspace(0.0, 2.0 * np.pi, samples)
    local = np.stack(
        [rim.semi_lateral * np.cos(t), rim.semi_ap * np.sin(t), np.zeros_like(t)], axis=1
    )
    world = local @ rotation.T
    return np.stack([world[:, 0], world[:, 2]], axis=1)


def _corner_pair(rim: EllipseRim, rotation: np.ndarray) -> np.ndarray:
    ends = np.array([[rim.semi_lateral, 0.0, 0.0], [-rim.semi_lateral, 0.0, 0.0]])
    world = ends @ rotation.T
    return np.stack([world[:, 0], world[:, 2]], axis=1)


def _outline_pair(rim: EllipseRim, rotation: np.ndarray) -> np.ndarray:
    projected = _rim_outline(rim, rotation)
    left = projected[np.argmin(projected[:, 0])]
    right = projected[np.argmax(projected[:, 0])]
    return np.stack([right, left])


def panel_a(ax: plt.Axes) -> None:
    rim = EllipseRim(20.0, 20.0 / 1.15)
    for psi, colour, style in ((0.0, "#4a4a4a", "-"), (30.0, "#c1272d", "-")):
        rotation = orientation_matrix(THETA_DEG, PHI_DEG, psi)
        xy = _rim_outline(rim, rotation)
        ax.plot(xy[:, 0], xy[:, 1], style, color=colour, lw=1.4, zorder=2)
        corners = _corner_pair(rim, rotation)
        ax.plot(
            corners[:, 0],
            corners[:, 1],
            "o--",
            color=colour,
            ms=5,
            lw=1.0,
            mfc=colour,
            zorder=4,
        )
        outline = _outline_pair(rim, rotation)
        ax.plot(
            outline[:, 0],
            outline[:, 1],
            "s:",
            color=colour,
            ms=5,
            lw=1.0,
            mfc="white",
            zorder=4,
        )
    ax.set_aspect("equal")
    ax.set_ylim(-15.0, 15.0)
    ax.set_xlabel("frontal detector, lateral (mm)")
    ax.set_ylabel("frontal detector, vertical (mm)")
    ax.set_title("(a) the same rim, two conventions", fontsize=9, loc="left")
    handles = [
        plt.Line2D([], [], color="#4a4a4a", lw=1.4, label="no axial rotation"),
        plt.Line2D([], [], color="#c1272d", lw=1.4, label="30\u00b0 axial rotation"),
        plt.Line2D(
            [], [], color="#777777", marker="o", ls="--", ms=5, label="material corners"
        ),
        plt.Line2D(
            [],
            [],
            color="#777777",
            marker="s",
            ls=":",
            ms=5,
            mfc="white",
            label="outline extremes",
        ),
    ]
    ax.legend(handles=handles, fontsize=6.5, loc="lower center", frameon=False, ncol=2)


def panel_b(ax: plt.Axes) -> None:
    psi = np.linspace(-30.0, 30.0, 121)
    rotations = [orientation_matrix(THETA_DEG, PHI_DEG, p) for p in psi]
    corner = [alpha_corner(r) for r in rotations]
    ax.plot(psi, corner, color="#c1272d", lw=1.6, label="material corners")
    greys = ["#111111", "#555555", "#8c8c8c", "#bdbdbd"]
    for ratio, colour in zip((1.0, 1.1, 1.2, 1.3), greys):
        rim = EllipseRim(20.0, 20.0 / ratio)
        tilt = [rim.alpha(r) for r in rotations]
        ax.plot(psi, tilt, color=colour, lw=1.3, label=f"outline, width/depth {ratio:.1f}")
    ax.axhline(THETA_DEG, color="#999999", lw=0.6, ls=":")
    ax.set_xlabel("axial rotation (degrees)")
    ax.set_ylabel("frontal tilt reported (degrees)")
    ax.set_title("(b) what each convention reports", fontsize=9, loc="left")
    ax.legend(fontsize=7, frameon=False, loc="upper left")


def panel_c(ax: plt.Axes, rims: list[dict]) -> None:
    ratio = np.array([r["width_over_depth"] for r in rims])
    departure = np.array([r["departure_pct"] for r in rims])
    error = np.array([r.get("error_outline", np.nan) for r in rims])
    finite = np.isfinite(error)
    scatter = ax.scatter(
        ratio[finite],
        departure[finite],
        c=error[finite],
        s=14,
        cmap="viridis",
        linewidths=0,
    )
    bar = ax.figure.colorbar(scatter, ax=ax, pad=0.02)
    bar.set_label("error from assuming no rotation (degrees)", fontsize=7)
    bar.ax.tick_params(labelsize=7)
    ax.axvline(1.0, color="#c1272d", lw=0.8, ls="--")
    ax.annotate(
        "a circular rim:\nan ellipse here would\ngive exactly zero",
        xy=(1.0, departure.max() * 0.98),
        xytext=(np.percentile(ratio, 97), departure.max() * 0.98),
        fontsize=7,
        color="#c1272d",
        va="top",
        ha="right",
    )
    ax.set_xlabel("width / depth of the rim")
    ax.set_ylabel("departure from the best-fit ellipse\n(% of mean radius)")
    ax.set_title(f"(c) the cohort, {finite.sum()} rims", fontsize=9, loc="left")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--rims",
        default="paper/data/outline_rims.json",
        help="per-rim file from tools/outline_convention.py --json",
    )
    parser.add_argument("--out", default="paper/figures/fig5_outline.png")
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args(argv)

    rims: list[dict] = []
    path = Path(args.rims)
    if path.exists():
        rims = json.loads(path.read_text(encoding="utf-8"))["rims"]
    else:
        print(f"no per-rim file at {path}; drawing panels (a) and (b) only")

    columns = 3 if rims else 2
    fig, axes = plt.subplots(1, columns, figsize=(3.6 * columns, 3.4))
    panel_a(axes[0])
    panel_b(axes[1])
    if rims:
        panel_c(axes[2], rims)
    fig.tight_layout()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=args.dpi)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
