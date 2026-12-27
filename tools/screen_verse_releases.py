"""Screen every VerSe release on disk for a coronal curve above 26.2 deg.

The published cohort (VerSe 2019 training) tops out at 26.19 deg, and three
referees asked whether the conclusions hold for larger curves. This screens
the remaining releases through *exactly* the pipeline in
``tools/coronal_shortfall.py`` -- same loader, same coverage filter, same
dimension check, same curve detection, same angle -- so that any case it
finds is measured the way the published numbers were and can be added
without re-deriving anything.

Two tables come out. The first is cohort-passing curves, which is the only
one a result may be drawn from. The second is every readable scan with its
largest curve and the filter it failed, which exists so that a large number
appearing nowhere in the first table cannot be mistaken for a missed case:
in the 2019 training release every curve above 30 deg was cervical or a
single-segment segmentation failure.

    python -I screen_releases.py D:/tmp/verse/dataset-verse19validation ...
"""

from __future__ import annotations

import io
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import nibabel  # noqa: E402
import numpy as np  # noqa: E402

from vertebra_xray_core import cobb, cobb3d  # noqa: E402
from vertebra_xray_core import ct as ctmod  # noqa: E402
from vertebra_xray_core import nomenclature as nom  # noqa: E402
from vertebra_xray_core.datasets import verse  # noqa: E402
from vertebra_xray_core.spine3d import Projection  # noqa: E402

PA = Projection(view="pa")
PUBLISHED_MAX = 26.19


def _region_span(upper: str, lower: str) -> str:
    regions = {nom.region_of(upper), nom.region_of(lower)}
    return "/".join(sorted(regions))


def screen(root: str) -> tuple[list[dict], list[dict], dict[str, int]]:
    names = {k: v for k, v in verse.VERSE_LEVELS.items() if k != 25}
    cohort: list[dict] = []
    allscans: list[dict] = []
    funnel = {"found": 0, "read": 0, "covered": 0, "plausible": 0}

    for sample in verse.find_samples(root):
        funnel["found"] += 1
        try:
            canonical = nibabel.as_closest_canonical(nibabel.load(str(sample.mask_path)))
            mask = np.asarray(canonical.dataobj).astype(np.int16)
            model, _ = ctmod.model_from_segmentation(mask, canonical.affine, names)
        except (ValueError, OSError) as exc:
            allscans.append(
                {
                    "subject": sample.subject,
                    "coronal": float("nan"),
                    "levels": "-",
                    "segments": 0,
                    "n": 0,
                    "region": "-",
                    "why": f"unreadable: {str(exc)[:40]}",
                }
            )
            continue
        funnel["read"] += 1

        cover = verse.coverage(model)
        flagged = tuple(model.meta.get("implausible") or ())
        why = []
        if not cover["spans_thoracolumbar"]:
            why.append("no thoracolumbar span")
        if not cover["contiguous"]:
            why.append("non-contiguous")
        if cover["spans_thoracolumbar"] and cover["contiguous"]:
            funnel["covered"] += 1
            if flagged:
                why.append(f"dimension check: {','.join(flagged)}")
            else:
                funnel["plausible"] += 1

        labels = list(model.labels)
        curves = cobb.cobb_angles(model.project(PA)).curves
        rows = []
        for curve in curves:
            measured = cobb3d.measure_between_levels(model, curve.upper_label, curve.lower_label)
            rows.append(
                {
                    "subject": sample.subject,
                    "coronal": float(measured.coronal_deg),
                    "pmc": float(measured.pmc_deg),
                    "levels": f"{curve.upper_label}-{curve.lower_label}",
                    "segments": abs(
                        labels.index(curve.upper_label) - labels.index(curve.lower_label)
                    ),
                    "n": len(model),
                    "region": _region_span(curve.upper_label, curve.lower_label),
                    "why": "; ".join(why) or "in cohort",
                }
            )
        if not rows:
            allscans.append(
                {
                    "subject": sample.subject,
                    "coronal": float("nan"),
                    "levels": "-",
                    "segments": 0,
                    "n": len(model),
                    "region": "-",
                    "why": "; ".join(why) or "no structural curve",
                }
            )
            continue

        allscans.append(max(rows, key=lambda r: r["coronal"]))
        if not why:
            cohort.extend(rows)
    return cohort, allscans, funnel


def _table(rows: list[dict], limit: int) -> None:
    print(
        f"  {'subject':<22} {'coronal':>8} {'3-D max':>8} {'levels':>10} "
        f"{'seg':>4} {'n':>3} {'region':<18} note"
    )
    for r in sorted(rows, key=lambda r: -(r["coronal"] if r["coronal"] == r["coronal"] else -1))[
        :limit
    ]:
        coronal = f"{r['coronal']:.2f}" if r["coronal"] == r["coronal"] else "-"
        pmc = (
            f"{r.get('pmc', float('nan')):.2f}"
            if r.get("pmc", float("nan")) == r.get("pmc", float("nan"))
            else "-"
        )
        print(
            f"  {r['subject']:<22} {coronal:>8} {pmc:>8} {r['levels']:>10} "
            f"{r['segments']:>4} {r['n']:>3} {r['region']:<18} {r['why']}"
        )


def main(roots: list[str]) -> None:
    all_cohort: list[dict] = []
    all_scans: list[dict] = []
    for root in roots:
        cohort, allscans, funnel = screen(root)
        name = root.rstrip("/\\").split("/")[-1].split("\\")[-1]
        for r in cohort:
            r["release"] = name
        for r in allscans:
            r["release"] = name
        print(
            f"\n=== {name} ===\n"
            f"  scans found {funnel['found']}, read {funnel['read']}, "
            f"covered {funnel['covered']}, passing the dimension check "
            f"{funnel['plausible']}; {len(cohort)} curves in cohort"
        )
        over = [r for r in cohort if r["coronal"] > PUBLISHED_MAX]
        print(f"  cohort curves above {PUBLISHED_MAX} deg: {len(over)}")
        all_cohort.extend(cohort)
        all_scans.extend(allscans)

    print(f"\n\n### cohort curves, all releases ({len(all_cohort)} curves) — largest 25")
    _table(all_cohort, 25)

    over = [r for r in all_cohort if r["coronal"] > PUBLISHED_MAX]
    print(f"\n### cohort curves above the published maximum of {PUBLISHED_MAX} deg: {len(over)}")
    for r in sorted(over, key=lambda r: -r["coronal"]):
        print(f"  {r['release']:<26} {r['subject']:<22} {r['coronal']:.2f}  {r['levels']}")

    print("\n\n### every readable scan's largest curve, cohort or not — largest 30")
    print("(for awareness only: a scan with a note other than 'in cohort' is not usable)")
    _table(all_scans, 30)


if __name__ == "__main__":
    main(sys.argv[1:])
