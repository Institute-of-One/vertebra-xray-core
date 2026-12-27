# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] — 2026-12-27

The revision of QIMS-2026-2623, answering the referees' requests for
measurements the first version did not make.

### Added

- `vertebra_xray_core/outline.py`: endplate rims as support functions and as
  best-fit ellipses, so a landmark convention can be measured rather than
  assumed. A circular rim makes the outline convention exactly invariant to
  axial rotation in closed form; real rims are not circles, and the residual
  bias is what `tools/outline_convention.py` measures.
- `tools/outline_convention.py`: the corner and outline conventions compared
  on 506 endplate rims from 68 VerSe scans, with per-rim measurements written
  to `paper/data/outline_rims.json`.
- `tools/make_outline_figure.py`: Figure 5.
- `tools/end_vertebrae.py`: the Cobb rule applied in the plane of maximum
  curvature and, as a control, in the coronal plane, so a change of end
  vertebrae can be attributed to the plane rather than to the search.
- `tools/screen_verse_releases.py`: all six VerSe releases passed through the
  cohort funnel, to find whether any public scan carries a curve above the
  training release's 26.2°.
- `tools/fetch_verse_masks.py` and `tools/draw_candidate_curve.py`.
- `tools/pedicle_requirement.py`: a curve-level sweep, which reports the error
  in the angle between two endplates rather than in one endplate normal, and
  an asymmetry sweep for pedicle separations and posterior offsets that
  differ from the normative table.
- `tools/coronal_shortfall.py`: `--only`, so one spine can be measured without
  pooling it into the cohort.
- The manuscript build: `paper/build_docx.py`, `paper/build_masked.py`,
  `paper/build_tracked_docx.py`, `paper/fill_dss_form.py`,
  `paper/form_fields.py`, and the checks in `tests/test_manuscript.py` and
  `tests/test_submission_ready.py`.

## [0.1.0] — 2026-09-22

First public release, accompanying Institute of One research note IORN-014.

### Added

- Biplanar reconstruction of vertebral orientation from endplate landmarks,
  with `solve_orientation` and `reconstruct_from_biplanar`.
- Pedicle landmarks as the third constraint, closing the system that four
  endplate corners per view leaves underdetermined, with a normative pedicle
  table measured from 394 VerSe vertebrae.
- Three-dimensional Cobb angles: the maximum over vertical planes, the
  centroid plane, and the dihedral angle between endplates.
- Structural curve detection and Cobb measurement from a single projection.
- Per-case uncertainty by bootstrap, separating the endplate-line and
  end-vertebra contributions.
- Vertebral orientation measured from CT segmentation masks.
- Training-free vertebral level assignment from the sagittal curvature
  reversal. Implemented and tested, but **not reported in IORN-014**: it is
  correct on standing phantom geometry and correct in only 4 of 30 supine
  VerSe scans, because supine positioning moves the sagittal inflection from
  T12 to L1. That posture dependence deserves its own report.
- Phantoms with closed-form angles, and a renderer that projects them as
  radiographs for figures.
- Five scripts under `tools/` that produce every number and figure in the
  paper.
