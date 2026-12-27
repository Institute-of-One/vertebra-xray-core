# Three-dimensional Cobb angle estimation from biplanar radiographs: resolving axial rotation using pedicle landmarks

*Every number reported here is produced by the scripts named in section 6,
and is reproducible from the accompanying repository and the public VerSe
release.*

---

## Title page

**Title.** Three-dimensional Cobb angle estimation from biplanar radiographs:
resolving axial rotation using pedicle landmarks

**Running title.** Pedicle landmarks resolve axial rotation in 3D Cobb angle

**Author.** Shuji Yamamoto

**Affiliation.** Institute of One, LISIT Co., Ltd., Tokyo 150-0044, Japan

**ORCID.** 0000-0001-9211-1071

**Correspondence.** Shuji Yamamoto, Institute of One, LISIT Co., Ltd., Tokyo 150-0044, Japan. E-mail: yamamoto@lisit.jp

**Counts.** Main text approximately 8,000 words (excluding the title page,
abstract, references, figure legends and tables); abstract 499 words; 8
figures; 11 tables; 23 references.

**Keywords.** scoliosis; Cobb angle; biplanar radiography; vertebral rotation;
measurement uncertainty

---

## Abstract

**Background.** A scoliosis is followed, braced and operated on a Cobb angle
measured in one plane on one frontal radiograph, although the deformity is
three-dimensional. Methods now compute a three-dimensional angle from the
endplate landmarks of the two films already taken. I asked whether the
quantity they return is determined by the landmarks they use, what a detector
must deliver to fix it, and whether the answer depends on how those landmarks
are defined.

**Methods.** A frontal film gives the tilt of the line joining an endplate's
left and right edges, a lateral film the tilt of the line joining its
anterior and posterior edges. Two measurements cannot fix three rotations, so
axial rotation is unconstrained. I added the two pedicle centroids, already
read on the frontal view for the Nash-Moe and Perdriolle rotation grades, as
a third constraint, because axial rotation displaces their projected midpoint
in proportion to their posterior offset. Quantities were evaluated on
phantoms with closed-form angles and on 28 spines (394 vertebrae) from the
public VerSe collection of supine computed tomography, which supplies real
vertebral orientations and real vertebral shapes. Detector error was injected
rather than observed.

**Results.** With four corners per view the recovered endplate normal was in
error by a median of 5.60° (maximum 22.84°), rising to 12.8° at 30° of axial
rotation; with the pedicles it was exact. Under injected error the residual
was a median of 0.43° at 1 mm, its 90th percentile crossing 1° at 0.85 mm. In the angle between two
endplates — what a clinician reads — perturbing all twelve landmarks together
left 3.19° of median error from the rotation assumption alone, removed
entirely by the pedicles, half removed at 1 mm and a sixth at 4 mm. Two
millimetres of error in the normative pedicle table, or of asymmetry between
the two pedicles, left 0.27° and 0.89°. The bias depends on where the
landmark sits: over 506 real endplate rims, marking the body's outline rather
than its corners reduced the median from 5.49° to 1.31° without removing it,
while the same rims made circular gave exactly zero. Across 70 cohort curves
the three-dimensional angle exceeded the coronal one in every case, medians
19.3° against 9.5°, but that excess is largely kyphosis read through a plane
a median of 53.6° from coronal, and the largest coronal curve is 26.2°.

**Conclusions.** The three-dimensional Cobb angle computed from biplanar
endplate landmarks is not identifiable as usually formulated. Two landmarks
already on the frontal film make it identifiable, with no extra view, no
extra dose and no extra landmark placed by hand. That establishes
mathematical identifiability and a landmark specification, not clinical
applicability: no landmark here was placed on a radiograph by anyone, and the
value of a three-dimensional angle over the coronal one remains to be shown
in patients. What follows immediately is that a pipeline measuring such an
angle can be held to a stated accuracy, and asked which plane family and
which landmark convention its number belongs to.

---

## 1. Introduction

The Cobb angle is the measurement on which scoliosis is diagnosed, monitored, braced and operated,
and it is defined on one coronal projection (1). Spinal deformity is
not confined to that plane.

That the coronal projection under-reads the deformity has been known since Péloux,
Fauchet, Faucon and Stagnara proposed the *plan d'élection*, an oblique view
taken perpendicular to the plane through the end vertebrae and the apex
(2), and it is formalised in the Scoliosis Research Society's
three-dimensional terminology (3). Recent work measures the plane of
maximum curvature from computed tomography (4) and estimates it
computationally (5). This paper claims none of that as new.

A recent method computes a three-dimensional scoliosis angle from four endplate angles
measured on a standing frontal and lateral pair, validated in 41 patients
against computed tomography, and reports a mean Cobb angle of 54° against a
mean three-dimensional angle of 60° (6,7). It is an appealing
construction because automatic landmark detectors produce exactly those inputs
(8). The construction infers a quantity that depends on three
rotations from two measurements. I ask whether it is identifiable, and if
not, what closes it.

Full biplanar reconstruction does not have this problem. The EOS biplanar
slot-scanning system and the deformable-model
pipelines fit a vertebra shape model to both silhouettes and recover axial
rotation to about 1.4–1.9° root mean square (9,10). The gap is specific
to measurement from a small set of endplate landmarks, which is the route a
fully automatic three-dimensional Cobb angle would take.

This paper contributes the following.

1. The biplanar endplate-landmark measurement is shown to be unidentifiable,
   and the resulting bias is quantified on phantoms and on real vertebral
   orientations.
2. Two pedicle landmarks are shown to close the system exactly, and the
   localisation accuracy required is stated.
3. A normative table of pedicle geometry from 394 vertebrae is reported,
   together with the demonstration that patient-specific geometry is not
   needed.
4. Secondary: the exact coupling between the measured lateral tilt and the
   true sagittal tilt; the invariance of the coronal Cobb angle to cone-beam
   divergence at zero axial rotation; and the agreement of three definitions
   of the three-dimensional angle.

---

## 2. Materials and Methods

### 2.1 Coordinate conventions and vertebral orientation

Right-handed patient frame: *X* towards the patient's left, *Y* anterior, *Z*
cranial. Vertebral orientation is *R* = *R*~y~(θ)·*R*~x~(φ)·*R*~z~(ψ), being
coronal tilt, sagittal tilt and axial rotation.

The order is not arbitrary. Because ψ acts first, about the vertebra's own
cranio-caudal axis, *R*·**e**~z~ = *R*~y~·*R*~x~·**e**~z~: the endplate normal,
and therefore every three-dimensional angle reported here, is independent of
axial rotation. The endplate's lateral and antero-posterior directions,
which are what a radiograph shows, are not. That asymmetry is the source of
the identifiability problem.

### 2.2 The biplanar measurement and what it constrains

A frontal radiograph gives α, the tilt of the line joining an endplate's left
and right edges. A lateral radiograph gives β, the tilt of the line joining
its anterior and posterior edges. For a vertebra at (θ, φ, ψ),

  tan β = −cos θ · tan φ    (ψ = 0)

so the measured lateral tilt is not the sagittal tilt; the discrepancy grows
with the coronal deformity. Two measurements, three unknowns: with ψ supplied
from outside, (θ, φ) follows by a two-parameter least-squares solve that was
exact over a grid of 2,601 orientations spanning ±40° in each angle (maximum
endplate-normal error < 10⁻⁶ °). With ψ unknown, it is not determined.

### 2.3 Pedicles as the third constraint

Figure 1 shows what this amounts to on a film: the four corners a detector
already places, and the two pedicle points it is being asked to add.

The pedicles lie lateral to the midline and, decisively, posterior to the
vertebral body. Writing their centroids in the vertebra's frame as (±*a*,
−*b*, 0), the projected midpoint of the pair leaves the body centre by
*b* sin(ψ) while their separation narrows as 2*a* cos(ψ). The midpoint is the
better-conditioned signal: its derivative at ψ = 0 is *b*, whereas the
separation's is zero. Both were used, the separation down-weighted by 0.3.

This is the geometry Nash and Moe graded visually (11) and Perdriolle
measured with a torsionmeter (12). Its use here is as the missing
constraint in a joint solve for all three rotations.

### 2.4 Which plane the three-dimensional angle is measured in

"The largest Cobb angle" requires the family of admissible planes to be
stated. The maximum over all planes is degenerate: for any two
non-parallel endplates there is a viewing direction making their traces
perpendicular, so the unrestricted maximum is 90° for every curve and carries
no information. Restricting to planes containing the cranio-caudal axis makes
the quantity well defined, and the restriction is physical: a radiograph of a
standing patient rotating about their own long axis realises exactly that
family.

Three quantities were computed and compared: the angle in the coronal plane;
the maximum over planes containing the cranio-caudal axis; and the dihedral
angle between the two endplates. The classical *plan d'élection* angle, in the
plane through the two end vertebrae's centroids and the apex, was computed as
a fourth. Clinical readers meet these names in different literatures, so
Table 1 states each one.

| name used here | what it measures | can a radiograph be taken in it? |
|---|---|---|
| coronal Cobb angle | tilt between the two end vertebrae's endplates, seen in the coronal plane | yes, the standing frontal film |
| maximum over vertical planes | the largest such tilt over all planes containing the patient's cranio-caudal axis | yes, by rotating the patient about their own long axis |
| *plan d'élection* angle | the tilt seen in the plane through the two end vertebrae's centroids and the apex (2) | only if that plane happens to be vertical, which it need not be |
| dihedral angle between endplates | the angle between the two endplate planes themselves, independent of any viewing direction | it is not a projection, so the question does not arise |

Table 1. The three-dimensional quantities compared in this paper. Used
without qualification, "three-dimensional Cobb angle" in this paper means the
maximum over vertical planes.

Because the coronal plane is one member of the vertical family, the maximum
over that family cannot be smaller than the coronal angle for any curve. The
direction of the difference is therefore arithmetic and is not a finding; what
is measured here is its size, how far from coronal the maximising plane lies,
and whether that gap behaves like scoliosis or like kyphosis seen obliquely.

### 2.5 Phantoms

Spines with prescribed Cobb angles, kyphosis, lordosis and axial rotation in
closed form, so that measured values can be compared with the values put in
rather than with another measurement. End-vertebra tilts are chained rather
than superposed, and tilt ramps are linear so curvature is piecewise constant, after the piecewise-circular description of normal sagittal alignment (13).

**What the simulated orientations cover.** Two different sweeps are used and
they are not interchangeable. The exactness of the inverse solve, with axial
rotation supplied, was checked on a 51 × 51 grid of coronal and sagittal
tilts spanning ±40° in each, 2,601 orientations in all. Every sweep that
reports a bias instead draws the three angles jointly and independently from
uniform distributions — coronal tilt ±35°, sagittal tilt ±30°, axial rotation
±30° — so each draw carries coronal, sagittal and axial deformity at the same
time rather than one at a time. The coronal range is per vertebra, and a Cobb
angle is the sum of the tilts of its two end vertebrae, so ±35° spans curves
to about 70°; the axial range reaches the apical rotation of a severe
adolescent idiopathic curve. The draws are uniform rather than drawn from a
scoliosis population, which means the reported medians are medians over that
range and not over patients.

**How landmark error was injected.** Three questions about error are kept
apart because they have different answers. The first perturbs one vertebra's
landmarks and reports the error in that vertebra's endplate normal. The
second perturbs every landmark of both end vertebrae at once — four corners
and two pedicles on each — and reports the error in the angle *between* the
two endplates, which is the quantity a clinician reads; this is the sweep of
section 3.10. Perturbations are independent and isotropic by default, which
is the conservative assumption: a displacement common to both ends of a chord
cancels exactly in that chord's tilt, so correlated error is less damaging
than independent error, and section 3.10 reports how the result moves as the
shared fraction is raised from none to all. The third holds the landmarks
exact and makes the assumed pedicle geometry wrong instead, either
symmetrically (section 3.4) or with the two pedicles displaced asymmetrically
about the midline while a symmetric table is assumed (section 3.9).

### 2.6 A rendered phantom radiograph

The phantom of section 2.5 is given vertebral bodies with cortical endplates,
pedicles, laminae, spinous and transverse processes, ribs, a shoulder girdle
and a pelvis, and placed in a torso containing aerated lungs, the mediastinum
and the abdomen; the volume is line-integrated along the beam to give the
films in Figure 1.

Anthropomorphic digital phantoms and digitally reconstructed radiographs are
long established (14), and nothing here is new as imaging physics:
scatter, beam hardening and trabecular texture are not modelled, and the
attenuation values were chosen to order correctly rather than to match a
measured spectrum. No result in this paper is measured from it. It is
used because the renderer and the measurement code share one geometry object,
so landmarks projected by the forward model of section 2.2 fall on the
anatomy that was drawn, and because it carries no patient data and no
third-party licence.

### 2.7 Real vertebral orientations from computed tomography

The Large Scale Vertebrae Segmentation Challenge collection, VerSe (15,16,17),
supplies hand-corrected
vertebral labels and segmentation masks. Extracting orientation from a mask is
not trivial and required three decisions, each invisible on a box phantom and
decisive on real vertebrae:

1. **The body is separated from the posterior elements by thickness, not
   direction.** A morphological opening by a 6 mm ball removes pedicles,
   laminae and processes and restores the body. Cutting along the
   antero-posterior axis at the pedicle narrowing instead leaves the
   transverse processes attached, giving body widths of 71–90 mm against a
   true 30–50.
2. **The in-plane orientation cannot come from the body's principal axes.** A
   thoracic body is as deep as it is wide (width/depth 0.8–1.3 in this
   cohort), so those moments are degenerate and the recovered axial rotation
   flips by 90° between neighbours: a median of 27° of apparent rotation on
   supine computed tomography (CT). The posterior elements resolve it.
3. **Nor can the endplate normal.** The two smaller moments of a lumbar body
   differ by under 20%. Planes were fitted to the opened body's superior and
   inferior surfaces instead.

Measured body dimensions agreed with published morphometry (18): heights within
1–2 mm at every level, widths within 2 mm below T4. An automated check on
dimensions and segmental angles flagged 2 of 30 scans, both at the cranial
edge of the field of view, and those two were the only scans where the
reconstruction was not exact.

**Searching the collection for a larger curve.** The cohort is the 2019
training release, whose largest coronal curve is 26.2°. To find whether any
public VerSe scan carries a larger one, all six releases — 2019 and 2020,
training, validation and test — were passed through this identical pipeline,
which reproduces the cohort funnel exactly on the training release before going
on to the others. Only segmentation masks and centroid files were read, no
computed tomography. The one spine the search returned is presented in section
3.7 on its own and pooled into nothing: no median, percentile, table or figure
statistic anywhere in this paper includes it.

### 2.8 Where the landmarks sit: material corners or the body's outline

Everything above takes the frontal landmarks to be the two ends of the
vertebra's own lateral axis — material points of the bone, which ride with it
and whose projections therefore move when it rotates. That is one model of
what is marked. A reader or a detector working from an image instead follows
the *outline* of the body, whose extremal points slide over the surface as the
vertebra turns. The two are different measurements, and which one is being
made decides how much axial rotation matters.

Modelling the superior endplate rim as an ellipse and projecting it
orthographically, the chord between the outline's two extremal points can be
written in closed form. For a circular rim both its frontal and its lateral
tilt become exactly independent of axial rotation, so under that convention
the unmeasured rotation would cost nothing at all. How far real rims are from
circular, and how far from elliptical, is therefore a question about anatomy
rather than about algebra, and it was measured.

Each vertebra's superior endplate rim was taken from the segmentation as the
support function of a slab lying just beneath the endplate surface, with the
pedicle bases cut away at the body's posterior wall and the body-isolation
erosion added back; eroding a convex set by a ball subtracts exactly that
radius from its support function, so the restoration is exact rather than
approximate. The support function was smoothed by a Fourier series, taking the
richest series that still describes a convex curve, because an unconstrained
fit to a rim with a flat posterior wall leaves the convex cone and puts the
landmark outside the body — drawn, those fits stand clear of their own points.
Representing the rim this way also makes the outline landmark vary
continuously with pose, which a rule that picks the nearest hull vertex does
not: such a rule is piecewise constant, and an inverse solved through it is
degenerate over whole regions of pose. Rims that needed more smoothing than a
six-harmonic series allows, or whose fit residual exceeded 1.5 mm, were not
measured rather than measured badly, and both counts are reported.

### 2.9 Scope

Landmark detection from radiographic pixels was not evaluated. Landmarks
were projected from the CT-derived model and detector error injected as a
stated perturbation. This isolates the measurement layer, which is the subject
of the paper.

### 2.10 Ethics

This study used the publicly available VerSe collection of de-identified spine
computed tomography, together with synthetic phantoms. No participants were
recruited by the author and no identifiable data were accessed, so no further
review board approval was sought. The approval for the underlying imaging is
held by the source collection: its retrospective evaluation was approved by
the local institutional review board with written informed consent waived
under Proposal 27/19 S-SR, and the scans were anonymised and defaced before
release (16). The work conformed to the Declaration of Helsinki as revised in
2013. No image from the collection is reproduced here: the two figure panels
derived from it plot measurements rather than images, and every other figure
is rendered from phantoms.

---

## 3. Results

### 3.1 Cohort

Of 80 scans in the VerSe 2019 training release, 48 were excluded because the
field of view did not span the thoracolumbar junction with sufficient
vertebrae on both sides and 2 failed to process, leaving 30; the automated
quality check passed 28. Those 28 hold 394 vertebrae with measurable
pedicles, and 26 of them carry at least one structural curve, 70 in all. Axial rotation
present: median 3.8°, 90th percentile 10.5°, maximum 26.4°.

The cohort is that release alone. The spine presented in section 3.7 is not
part of it and enters none of the aggregates below.

**How a curve was identified.** The spine was decomposed from its own tilt
profile, not from a threshold on any single angle. The mid-body tilt of every
vertebra was computed in the frontal projection; its turning points divide the
spine into runs of one curvature sense; a run whose total tilt change was
under 5° was absorbed into its neighbour rather than reported; and each
surviving run was reported as one curve, its angle taken between the superior
endplate of the upper end vertebra and the inferior endplate of the lower one,
as the Scoliosis Research Society defines it. "Structural" is used here in
this geometric sense only — a run of consistent curvature of at least 5°,
delimited by the vertebrae where the tilt reverses. It does not carry the
clinical meaning of a curve that fails to correct on side-bending, which no
supine computed tomography can establish. Of the 70 curves so identified, 38
measured under 10°, which is below the threshold at which scoliosis is
diagnosed at all: this is a general and fracture collection, and most of what
it contains is ordinary spinal alignment rather than deformity.

### 3.2 Without the pedicles, the measurement is biased

Over orientations drawn uniformly across the anatomical range (coronal ±35°,
sagittal ±30°, axial ±30°), the endplate normal recovered from four corners
per view was in error by a median of 5.60°, 90th percentile 12.82°, maximum
22.84°, growing linearly with the rotation present to 12.8° at 30°.

Table 2 and Figure 2a.

### 3.3 Two pedicle landmarks make it identifiable

With exact pedicles the solution was exact (maximum error 2.5 × 10⁻¹² ° over
500 random orientations). Under injected localisation error:

Table 2. What the pedicles buy, and what they cost in landmark accuracy.
Aggregated over draws from the anatomical range of orientations on a
phantom, not over vertebrae or patients.

| pedicle localisation error | median | 90th pct | maximum |
|---|---|---|---|
| none (four corners only) | 5.60 | 12.82 | 22.84 |
| 3 mm | 1.25 | 3.37 | 7.23 |
| 2 mm | 0.82 | 2.56 | 5.57 |
| 1 mm | 0.43 | 1.18 | 1.97 |
| 0.5 mm | 0.21 | 0.57 | 1.50 |
| 0.25 mm | 0.10 | 0.27 | 0.68 |
| exact | 0.00 | 0.00 | 0.00 |

Degrees of endplate-normal error. Figure 2b.

The 90th-percentile residual is 0.57° at 0.5 mm and 1.18° at 1 mm, so it
crosses 1° at about 0.85 mm. Published whole-spine
landmark detectors report median localisation errors of 1.5–2.4 mm cervical,
2.1–3.0 mm lumbosacral and 2.4–4.3 mm thoracic (19,20,21), so a
millimetre is a target rather than a current capability. At 3 mm — the thoracic spine as
reported today, and where the deformity usually is — the median bias still
falls from 5.60° to 1.25°.

### 3.4 A normative pedicle table is sufficient

Taking the half-separation and posterior offset from a table rather than
measuring them cost a median of 0.13° at 1 mm of table error and 0.27° at
2 mm. The interquartile spread observed across the 394 vertebrae was 12.3–15.4 mm
in separation and 25.0–29.4 mm in posterior offset, inside the regime where it
does not matter. Figure 2c, Table 3.

Table 3. Normative pedicle geometry by level. Each entry is the median over
the 394 vertebrae of the cohort, pooled across patients; the spread behind
each median is reported by the script that regenerates the table.

| level | T1 | T4 | T7 | T10 | T12 | L1 | L3 | L5 |
|---|---|---|---|---|---|---|---|---|
| half-separation (mm) | 16.6 | 11.9 | 13.3 | 14.1 | 11.8 | 13.1 | 16.2 | 19.7 |
| posterior offset (mm) | 18.4 | 24.0 | 27.2 | 27.5 | 27.6 | 29.1 | 29.7 | 25.6 |

The posterior offset carries the rotation signal and runs from 18 mm at T1 to about 30 mm in the lumbar spine, so one degree of rotation displaces the
projected midpoint by 0.32–0.52 mm. The table is regenerated by
`tools/normative_pedicles.py`, which reports the spread behind each median. That, not the endplate geometry, sets the
millimetre requirement.

### 3.5 Real orientations

Pooling the 394 VerSe vertebrae with measurable pedicles, the median endplate
normal error was 0.55° without the pedicles and 0.16° with them at 1 mm of
localisation error and the normative table. (Section 3.8 aggregates the same
quantity differently, taking the worst vertebra in each spine and then the
median across spines, which is the larger number a reader should hold a
pipeline to.) Rotations in this cohort are
modest (median 3.8°), so the phantom carries the scoliotic range.

### 3.6 The coronal projection always reports less, and the measurement plane is nowhere near coronal

Across all 70 curves, from 26 spines, the three-dimensional angle exceeded the
coronal angle; in none was the coronal angle the larger.

Table 4. The four angle definitions on the same curves. Aggregated over the
70 structural curves of the cohort, pooled across the 26 spines; a spine
contributing two curves contributes two rows to the pool.

| | median | 90th pct | maximum |
|---|---|---|---|
| coronal | 9.53 | 16.18 | 26.19 |
| maximum over vertical planes | 19.30 | 33.62 | 45.64 |
| *plan d'élection* (centroid plane) | 19.75 | 33.65 | 45.55 |
| dihedral angle between endplates | 18.78 | 33.55 | 45.53 |

Degrees, per curve. The three three-dimensional definitions agree to within
1.0° at the median, so the conclusion does not depend on which is chosen. The
centroid plane is tilted a median of 5.2° (maximum 28.9°) from vertical, which
places it outside the family a rotating radiograph can realise and explains
the seven curves in which its angle exceeded the vertical-plane maximum.

Figure 3.

**The ratio is not the finding.** The plane of maximum curvature lies a median
of 53.6° from coronal (90th percentile 76.1°) (Figure 4), and over the same level pairs
the sagittal angle has a median of 15.60° against the coronal 9.53°. In a
spine that is nearly straight coronally and normally kyphotic sagittally, the
maximising plane rotates towards the sagittal and reports the kyphosis, so a
three-dimensional angle around twice the coronal one is what the geometry
requires and is not evidence about scoliosis. Stratified by the size of the
coronal curve, the ratio falls rather than holds:

Table 5. The same 70 curves stratified by the size of the coronal curve.
Aggregated over curves within each band; the bands partition the same pool
as Table 4 and are not independent samples of anything.

| coronal band | n | coronal | three-dimensional | ratio | plane from coronal |
|---|---|---|---|---|---|
| 0–10° | 38 | 6.62 | 12.49 | 1.89 | 57.5° |
| 10–20° | 29 | 12.06 | 21.66 | 1.80 | 51.5° |
| 20–30° | 3 | 24.12 | 29.66 | 1.23 | 36.6° |
| ≥ 30° | 0 | — | — | — | — |

Medians, degrees. The three curves at or above 20° give ratios of 1.13, 1.25
and 1.28 individually, and all three are lumbar, with apices at L3, L2 and L4.
The empty row is what section 3.7 addresses, for one patient and no more.

**Cohort caveat.** VerSe is a general and fracture CT collection, not a
scoliosis cohort. Of 80 scans, 30 span the thoracolumbar junction contiguously,
28 pass the dimension check of section 2.7, and 26 carry at least one
structural curve; the largest coronal curve among them is 26.2° and none
reaches 30°. What this establishes on real anatomy is the direction of the
shortfall, and its mechanism — the plane in which the deformity is largest is
not the plane the measurement is made in, by a wide margin. The magnitude of
the shortfall in scoliosis is not established here and cannot be from this
dataset. Section 3.7 presents the one spine in the entire public collection
that does carry curves above 26.2°.

### 3.7 The one spine in the collection above the cohort maximum

Screening all 374 scans of the six public releases through the pipeline of
section 2.7 yielded 166 spines spanning the thoracolumbar junction
contiguously, 142 of those passing the dimension check, and 293 structural
curves. Exactly two of those curves exceed the cohort
maximum of 26.2°, and both are in one spine, sub-verse080 of the 2019
validation release. That spine is contiguously labelled from T4 to L4, 13
vertebrae, with no vertebra flagged by the dimension check, and it carries a
structural double curve.

Table 6. The two curves of the one spine above the cohort maximum. Not an
aggregation: these are the two individual curves of a single patient, pooled
with nothing and excluded from every other table and figure in this paper.

| curve | coronal | vertical-plane maximum | *plan d'élection* | dihedral | sagittal over the same levels | plane from coronal |
|---|---|---|---|---|---|---|
| T4–T10, apex T7 | 39.5 | 53.3 | 52.9 | 53.0 | 38.5 | 43.9 |
| T10–L3, apex L1 | 35.1 | 36.9 | 34.3 | 36.8 | 12.7 | 18.9 |

Degrees. Two curves in one patient are a case and not a sample, and no
statistic is taken from them. What they reach, and the cohort cannot, is this.

The shortfall at this size is not kyphosis read through a rotated plane.
Section 3.6 warns that in a spine nearly straight coronally and normally
kyphotic, the maximising plane swings towards the sagittal and reports the
kyphosis. Here the upper curve is 39.5° coronally against 38.5° sagittally over
the same levels, so neither dominates, and the plane still lies 43.9° from
coronal and reports 53.3°. Its apex is thoracic, at T7; the cohort's three
curves above 20° are all lumbar.

The ratio falls with curve size and the excess does not vanish. These two
curves give 1.35 and 1.05 against cohort medians of 1.89 at 0–10° and 1.80 at
10–20°, their measurement planes 43.9° and 18.9° from coronal against 57.5° and
51.5°. That column is the mechanism: a large coronal curve pulls the maximising
plane back towards coronal, which is why the ratio falls, and not the whole
way, which is why 13.8° and 1.9° of understatement remain.

Those two excesses differ sevenfold in the same patient on the same scan, the
upper above every ratio in the cohort's 20–30° band and the lower below all of
them, which is the size of what one case settles. Both are the open stars of
Figure 3a. For the lower curve the *plan d'élection* angle falls below the
coronal reading, its plane leaning 20.3° out of vertical against a cohort
median of 5.2°, which is not a plane a rotating radiograph can realise at all
(section 2.4).

**It also moves the levels the curve is measured between.** The end vertebrae
are not a presentational detail: they are the levels a fusion is planned
around, so a construction that selects a different pair matters more than one
that reports a different number between the same pair. Running the Cobb rule
itself — the most tilted endplate either side of the apex — in the plane of
maximum curvature rather than in the coronal plane moved the lower end
vertebra caudally in both of this spine's curves, T4–T10 to T4–T12 and T10–L3
to T10–L4, raising the angle by 0.9° and 5.3°. Run in the coronal plane the
same rule returns this spine's own coronal end vertebrae for both curves, so
the shift belongs to the plane and not to the search. The same comparison over the
cohort is reported in neither direction, because in a cohort whose
measurement planes sit a median of 53.6° from coronal the tilt profile being
searched is dominated by kyphosis, so its turning points are where the
kyphosis ends and not where the scoliosis does; the question is the right one
and this collection cannot answer it. One patient settles nothing either. It
does show that the level selection is a thing the construction can change,
and so a thing a standing scoliosis series has to be asked about.

### 3.8 Robustness to landmark error

Medians across the 28 spines of the worst vertebra in each spine, with
isotropic Gaussian error on every corner before any measurement. Per-vertebra
medians over the pooled 394 vertebrae are several times smaller (section 3.5);
the per-spine worst case is reported here because a measurement is only as
good as the level a reader happens to need.

Table 7. Sensitivity to corner localisation error. Aggregated by taking the
worst vertebra in each of the 28 spines and then the median across spines —
deliberately not the pooled per-vertebra aggregation of section 3.5, which
gives values several times smaller on the same data.

| corner error | 0 mm | 0.5 mm | 1.0 mm | 2.0 mm |
|---|---|---|---|---|
| endplate normal error, ψ supplied | 0.00 | 2.12 | 4.22 | 8.34 |
| endplate normal error, ψ assumed zero | 3.26 | 3.62 | 5.25 | 8.73 |
| three-dimensional minus coronal | 8.52 | 6.20 | 5.65 | 6.90 |

Degrees. The geometric basis of measurement uncertainty in radiographic spinal angles has been set out recently (22); here the shortfall does not wash out. At about 1 mm the zero-rotation
assumption and the detector contribute equally; below that the assumption
dominates, so for a well-localised study it is the assumption, not the
detector, that limits the result.

### 3.9 How wrong the normative pedicle table may be

Section 3.4 moves both pedicles together, which is the error a table of mean
dimensions makes on a symmetric vertebra. A deformed vertebra is not
symmetric: the two pedicles may differ in length, one may be hypoplastic, and
the posterior offset the table assumes may be wrong for that level in that
patient. Both failures were measured separately, with the landmarks placed
exactly and only the assumed geometry wrong.

Table 8. How wrong the normative pedicle table may be before it matters.
Aggregated over draws from the anatomical range of orientations on a
phantom; the geometry is varied, the landmarks are exact.

| error in the assumed geometry | median | 90th percentile | maximum |
|---|---|---|---|
| asymmetry between the two half-separations, 1 mm | 0.44 | 0.58 | 0.67 |
| 2 mm | 0.89 | 1.16 | 1.32 |
| 4 mm | 1.77 | 2.30 | 2.66 |
| 6 mm | 2.66 | 3.46 | 4.10 |
| posterior offset wrong by 2 mm | 0.40 | 1.09 | 2.40 |
| 4 mm | 0.83 | 2.17 | 5.41 |
| 8 mm | 1.61 | 4.37 | 12.27 |

Degrees of endplate-normal error, over the anatomical range, 2,000 draws per
row. Asymmetry is benign and almost exactly linear: the recovered rotation
takes the mean of the two half-separations, so a pedicle displaced to one
side is half-corrected by the other. An error in the posterior offset is the
more dangerous of the two, because it scales the whole rotation estimate
rather than shifting it, and its tail is long — 4 mm, which is a gross
misassumption for a single level, still leaves a median under a degree, but
its worst case is 5.41°. Both remain smaller than the 5.60° bias the pedicles
remove. This is a sensitivity analysis over assumed geometry, not an
observation of deformed anatomy: no scoliotic or hypoplastic pedicle was
measured in this study.

### 3.10 The error in the angle a clinician reads

Everything above is the error in one endplate normal. A Cobb angle is the
angle between two, and both are measured from landmarks the same detector
placed. All twelve landmarks — four corners and two pedicles on each of two
vertebrae, drawn independently over the anatomical range — were perturbed
together.

Table 9. Error in the angle between two endplates, the quantity a clinician
reads. Aggregated over draws from the anatomical range on a phantom, with
all twelve landmarks of the two end vertebrae perturbed independently in
each draw — not the single-endplate aggregation of Tables 2 and 7.

| corner error | pedicle error | without pedicles | 90th percentile | with pedicles | 90th percentile |
|---|---|---|---|---|---|
| 0.0 mm | 0.0 mm | 3.19 | 11.06 | 0.00 | 0.00 |
| 0.5 mm | 0.5 mm | 3.64 | 11.67 | 1.08 | 2.64 |
| 1.0 mm | 1.0 mm | 4.11 | 12.30 | 2.06 | 5.20 |
| 2.0 mm | 2.0 mm | 6.20 | 15.29 | 4.21 | 10.36 |
| 2.0 mm | 3.0 mm | 6.03 | 14.79 | 4.07 | 10.28 |
| 4.0 mm | 4.0 mm | 9.71 | 25.09 | 8.23 | 20.63 |

Degrees of error in the angle between two endplates, 2,000 draws per row.
The first row is the bias alone, with no detector error at all: 3.19° of
median error purely from assuming no axial rotation, which the pedicles
remove exactly. From there the advantage narrows as the detector worsens —
half the error at 1 mm, a third at 2 mm, a sixth at 4 mm — because beyond
about 2 mm the detector's own noise, not the missing rotation, is what the
measurement is made of. The sixth row answers a natural objection directly:
pedicles localised *worse* than the corners still help, because they are
solving for a quantity nothing else constrains.

Whether the perturbations are independent matters, and independence is the
conservative choice. A displacement common to both ends of a chord cancels
exactly in that chord's tilt, so as the shared fraction of the error rises
the curve-level error falls away:

Table 10. The same measurement as the error becomes correlated. Aggregated
as Table 9, at 2 mm on every landmark, varying only how much of each
displacement is common to all twelve landmarks.

| fraction of the 2 mm error shared by every landmark | median | 90th percentile |
|---|---|---|
| none | 4.16 | 10.25 |
| half | 3.41 | 8.89 |
| nine tenths | 2.17 | 5.36 |
| all | 0.79 | 2.99 |

Degrees, with pedicles. Real detector error is partly systematic, so the
independent rows above are an upper bound on what a real detector of the same
nominal accuracy would produce.

### 3.11 Corners or outline: the bias falls fourfold and does not vanish

Everything above places the frontal landmarks at the ends of the vertebra's
own lateral axis. If instead they are the extremal points of the projected
body — what a reader following an outline marks — then for a perfectly
circular endplate rim both the frontal and the lateral tilt are *exactly*
independent of axial rotation, in closed form and not approximately. Under
that convention, on that shape, the unmeasured rotation would cost nothing at
all and no third landmark would be needed. Figure 5a and 5b.

Thoracic endplates are close to that shape. Over 506 rims from 68 scans the
width-to-depth ratio has a median of 1.071, and in the thoracic spine
specifically it is 1.000: as deep as they are wide, exactly as the phantom's
aspect ratios already implied. The premise is correct.

The conclusion does not follow, because a real endplate rim is not an
ellipse. Measured against the best-fit ellipse, the rims depart from it by a
median of 9.84% of their mean radius (10th to 90th percentile 6.80 to
14.53%), and that irregularity carries rotation information which a smooth
oval does not. Figure 5c.

Table 11. Endplate-normal error from assuming no axial rotation, under each
landmark convention. Aggregated over 506 endplate rims, pooled across every
scan with a measurable thoracic or lumbar rim; each rim's entry is its own
median over the anatomical range of orientations.

| landmark convention | median | 90th percentile | maximum |
|---|---|---|---|
| material corners, as sections 3.2 to 3.10 measure it | 5.49 | 6.93 | 8.29 |
| outline of the real rim | 1.31 | 3.80 | 9.31 |
| the same rims made perfectly circular | 0.00 | 0.00 | 0.00 |

Degrees. The third row is the control: made circular, the same rims give
exactly zero, which confirms that what remains in the second row is the shape
of the rim and not a numerical artefact of the fit. Of the 1.31°, a pure
ellipse of the measured median aspect ratio would account for about 0.8°, so
roughly a third of the residual bias comes from the rims not being ellipses
at all. A pure ellipse gives 0.00° at a ratio of 1.00, 1.06° at 1.10 and
3.23° at 1.30, which is how much of the effect the aspect ratio alone can
explain.

The counts behind those three rows: 506 rims were measured, from 68 scans,
350 of them thoracic and 156 lumbar; 163 further rims were rejected as
implausible in size or shape for a thoracolumbar body; and of the 506
measured, 67 are represented by their best-fit ellipse because no convex
harmonic fit held to within 1.5 mm.

That last group understates rather than overstates the finding: an ellipse is
smoother than the rim it replaces and therefore carries less rotation signal,
so those 67 rims contribute less bias under the outline convention than their
true shape would. The 163 rejections are extraction failures, where the slab
beneath the endplate returned something that is not a vertebral body rim.

This also explains a discrepancy visible in the submitted manuscript and
noticed by a reviewer: the cohort's no-pedicle error of 3.26° (section 3.8)
sits below the phantom's 5.60°, and the reason is that the phantom's
landmarks are corners while a segmentation's rim is partly outline-like. The
honest summary is that the convention matters by a factor of four, that it
must therefore be stated with any three-dimensional angle, and that under
either convention the pedicles remove a bias that is otherwise there.

### 3.12 Secondary findings

**Cone-beam divergence.** With no axial rotation the chord a reader marks on a
frontal film lies in a plane of constant depth, so both ends are magnified
identically and the coronal tilt is exactly invariant (difference < 10⁻¹³ °).
At 20° of axial rotation the same comparison gives 4.5° (Figure 6). Treating a long film
as a parallel projection is an identity, not an approximation, until the spine
rotates.

**Lateral films under-read kyphosis in scoliosis.** Coronal tilt swings the
body's antero-posterior axis out of the sagittal plane, so the
anterior-to-posterior chord is not the sagittal trace of the endplate. On
phantoms the T1–T12 sagittal angle was under-read by 0.0°, 1.7°, 3.5° and 8.0°
at main thoracic curves of 0°, 25°, 50° and 75°. Figure 7.

**Uncertainty decomposition.** Under corner error the choice of end vertebrae
contributed none of the variance below 1.5 mm, 6% at 2 mm, a third at 3 mm and
half at 4 mm. This is a lower bound on the discrete term: independent corner
jitter is a poor model of how two readers come to disagree about which
vertebra ends a curve (23). Figure 8.

---

## 4. Discussion

**What the result means.** The three-dimensional Cobb angle is attractive
precisely because it can be computed from landmarks an automatic detector
already produces. That computation, as formulated, asks the data for
something the data do not contain. The remedy is cheap: two more points, on a
view already being processed, whose anatomical basis has been used clinically
since 1969.

**Why the specification matters more than the bias.** Reporting that a method
is biased is of limited use unless the fix is actionable. The contribution
here is the accuracy target — under a millimetre for a 90th-percentile
residual below a degree — and the finding that pedicle geometry need not be measured per
patient, which removes what would otherwise be an obstacle to deployment.

**Detectors are not there yet, and it still helps — but less than the
endplate normal suggests.** At the 2.4–4.3 mm reported for thoracic
landmarks, the pedicles reduce the median bias on a single endplate normal by
a factor of four. The thoracic spine is simultaneously where detectors are
weakest and where the deformity usually is, so that is the row that matters.
The angle a clinician reads is not one endplate normal but the angle between
two, measured from landmarks a single detector placed, and section 3.10 shows
that the advantage is a strong function of accuracy: the bias is removed
entirely when the landmarks are exact, half the curve-level error goes
at 1 mm, a third at 2 mm and a sixth at 4 mm, where the detector's own noise
dominates whatever the pedicles contribute. The
specification is therefore not a formality. A pipeline that adds pedicle
landmarks without reaching the accuracy to place them buys little.

**On the choice of measurement plane.** A three-dimensional Cobb angle needs
its plane family stated, because the unrestricted maximum is 90° for every
spine. The vertical-plane family is the physically realisable one. That three
definitions agree at the median is reassuring for anyone comparing across the
literature, and the cases where they diverge are those in which the *plan
d'élection* tilts furthest out of vertical.

**What one spine above 26° adds.** It rules out the reading that the shortfall
of section 3.6 is an artefact of coronally straight spines measured in a plane
that has swung into the sagittal and is reporting kyphosis: at 39.5° of coronal
curve, thoracic apex, sagittal angle no larger, the plane still sits 44° from
coronal. It fixes no magnitude, its own two curves disagreeing more widely than
the cohort's entire 20–30° band. Standing series from a scoliosis clinic remain
what the magnitude needs.

### 4.1 What this changes for anyone measuring scoliosis

**Measure the pedicles, and say so.** A three-dimensional angle built from
endplate landmarks alone is not a measurement of a rotated spine; it is a
measurement of a spine assumed not to be rotated, and the assumption fails
where scoliosis is worst. Anyone specifying, building or buying an automatic
Cobb pipeline can act on that today, because the remedy needs no new
projection, no new equipment and no new radiation: the two pedicle centroids
are on the frontal film already, and the detector is already processing it.
What the clinician does is unchanged — no extra landmark is placed by hand,
and no extra view is requested.

**Report the plane family and the landmark convention with the number.** Two
systems reporting a "three-dimensional Cobb angle" can differ by the whole
effect studied here if one maximises over vertical planes and the other uses
the *plan d'élection*, or if one marks material corners and the other the
body's outline (section 3.11). Neither choice is wrong; leaving it unstated
makes the numbers incomparable, and this paper's own three definitions agree
within 1.0° only because they were computed on the same landmarks.

**Complement, not replace.** Every threshold in current practice — the 10°
at which scoliosis is defined, the 25° at which bracing is usually
considered, the 45–50° at which surgery is discussed — is written in the
coronal Cobb angle and validated against outcomes measured in it. Nothing
here licenses substituting a systematically larger number for it. The
three-dimensional quantity is an additional descriptor, and the honest claim
for it is that it is now measurable from the films already taken.

**What it could support, once validated.** Three uses follow from what the
construction returns, and each is a study that can now be designed rather
than a result claimed here. The per-vertebra axial rotation turns the
Nash-Moe and Perdriolle gradings, which are read by eye in categories, into a
continuous measurement from the same film. The orientation of the plane of
maximum deformity distinguishes curves that are indistinguishable coronally,
which is what a plane-of-election view was invented to show and what an
oblique radiograph now need not be taken to obtain. And because the
three-dimensional construction can move the end vertebrae and the neutral
vertebra, which are what fusion levels are chosen from, the first clinical
question worth asking is how often it does so and in which direction — a
question that needs only a standing biplanar series with hand-checked levels,
and that this paper's measurement layer is what makes answerable.

**From supine computed tomography to a standing film.** The identifiability
result, the pedicle constraint and the accuracy requirement are properties of
the projection geometry and of vertebral shape, not of posture: a vertebra
projected from a standing film obeys the same algebra as one projected from a
supine scan. What posture does change is the distribution of orientations.
Standing increases lumbar lordosis, usually increases curve magnitude, and
increases apical axial rotation, so every magnitude derived here from supine
computed tomography — the 3.8° median rotation, the coronal shortfall of
section 3.7, the aspect ratios of section 3.11 — should be read as a lower
bound on what a standing film would show, and the phantom sweeps, which
prescribe rotation to 30°, are what covers the standing range.

### 4.2 Limitations

1. Landmark detection from pixels is outside the scope by design, and no
   result here is measured from a radiograph, real or rendered: the
   measurement layer is characterised given landmarks, with the required
   landmark accuracy stated so that a detector can be held to it. An
   end-to-end evaluation on standing films with detected landmarks remains
   to be done.
2. VerSe is supine axial CT, not standing radiography, and is a general and
   fracture collection rather than a scoliosis cohort. Two consequences follow
   and they are not the same. Exactly one spine in all six public releases
   carries a coronal curve above 26.2°, so the evidence at larger curves is a
   single case (section 3.7) and not a sample. Separately, axial rotation in
   supine CT is modest — a median of 3.8° here, and no greater in the other
   five releases — so the rotation dependence of the measurement is
   characterised on phantoms, where rotation is prescribed in closed form and
   swept to 30°, and is not validated on patients at the rotations scoliosis
   presents.
3. The size of the bias depends on where the landmarks are taken to sit.
   Section 3.11 measures both conventions and finds the bias smaller under
   outline landmarks but not removed by them; the exact cancellation holds
   only for a circular rim, which no vertebra in the cohort has. A reader or
   a detector that marks something between the two conventions — part outline,
   part remembered corner — is not characterised here.
4. The quality check on segmentation is a heuristic, though it flagged exactly
   the scans where the reconstruction failed.
5. The endplate rims of section 3.11 are taken from segmentation masks at
   roughly a millimetre's resolution, and a rim that needed more smoothing
   than a six-harmonic support function allows was not measured rather than
   measured badly; the number of rims excluded for that reason is reported.

A training-free method for assigning vertebral levels from the sagittal
curvature reversal was developed alongside this work and is deliberately
held for a separate report. It is correct in every phantom case tested with
standing geometry, but correct in only 4 of 30 supine VerSe scans and within
one level in 21 of 30, because supine positioning flattens lumbar lordosis and
moves the sagittal inflection from T12 to L1. That posture dependence is worth
reporting on its own; included here it would dilute the argument and could not
be evaluated fairly, since no public dataset provides standing biplanar series
with hand-checked levels.

---

## 5. Conclusions

The three-dimensional Cobb angle computed from biplanar endplate landmarks is
not identifiable as it is usually formulated: two measured tilts cannot fix
three rotations, and the quantity returned is the one belonging to a spine
assumed to be unrotated. Two landmarks already present on the frontal film,
the pedicle centroids, close the system exactly, and the accuracy needed to
place them is stated here rather than left to be discovered — about a
millimetre for a residual below a degree, with most of the bias removed well
before that, and no patient-specific pedicle measurement required.

What that establishes is mathematical identifiability and a measurement
specification, not clinical applicability. The demonstration is on phantoms
with closed-form angles and on supine computed tomography, with detector
error injected rather than observed; no landmark in this study was placed on
a radiograph by anyone, and the clinical value of a three-dimensional angle
over the coronal one remains to be shown in patients.

The practical consequence is nonetheless immediate and does not wait for that
evidence. An automatic pipeline measuring a three-dimensional angle from two
films can be held to a landmark specification that is now written down, and
can be required to state the plane family and the landmark convention its
number belongs to. For the clinician nothing changes at the viewing station:
the same two radiographs, the same two films' worth of dose, no extra
landmark placed by hand. What changes is that the number coming back can be
made to mean what it claims to mean, and that per-vertebra axial rotation and
the orientation of the plane of maximum deformity — until now the province of
an oblique view or a computed tomogram — become quantities a standing
biplanar pair can be asked for.

## 6. Reproducibility

All results are produced by `tools/pedicle_requirement.py`,
`tools/validate_verse.py`, `tools/coronal_shortfall.py`,
`tools/normative_pedicles.py`, `tools/screen_verse_releases.py`,
`tools/outline_convention.py`, `tools/end_vertebrae.py`,
`tools/make_figures.py`, `tools/make_outline_figure.py` and
`tools/make_verse_figure.py` in the accompanying
repository
https://github.com/Institute-of-One/vertebra-xray-core,
archived at https://doi.org/10.5281/zenodo.22893477, over the public VerSe releases. Every figure
except Figure 3 is generated from phantoms; Figure 3 plots measurements
computed from the public collection rather than any image from it.

The spine of section 3.7 is found by `tools/screen_verse_releases.py` and then
measured by the same `tools/coronal_shortfall.py` that produces section 3.6,
restricted to it with `--only sub-verse080`.

Each table states the population it is aggregated over, because they are not
the same, and the differences are large enough to change a number severalfold:

| aggregated over | sections |
|---|---|
| draws from the anatomical range of orientations, on a phantom | 3.2, 3.3, 3.4, 3.9, 3.10 |
| vertebrae, pooled across the cohort | 3.5 |
| the worst vertebra in each spine, then across spines | 3.8 |
| structural curves, pooled across the cohort | 3.6 |
| endplate rims, pooled across every scan with a measurable rim | 3.11 |
| one spine, pooled with nothing | 3.7 |

No number in this paper was transcribed between aggregations.

---

## Author Contributions

Shuji Yamamoto is the sole author and performed all of the following:

(I) Conception and design;
(II) Administrative support;
(III) Provision of study materials or patients — not applicable, no patients
were involved;
(IV) Collection and assembly of data;
(V) Data analysis and interpretation;
(VI) Manuscript writing;
(VII) Final approval of manuscript.

---

## Acknowledgment

*Funding:* None. The Article Processing Charge, if the article is accepted,
is met by LISIT Co., Ltd. as an internal cost; no external grant supported
this work.

None.

---

## Footnote

*Reporting Checklist:* No EQUATOR reporting guideline was identified that
covers a study of this kind, which characterises a measurement layer rather
than a diagnostic test, a trial or an observational cohort. The editorial
office's guidance is sought in the cover letter, and any checklist it
nominates will be completed.

*Data Sharing Statement:* All data underlying this article are public. The
cohort's vertebral orientations and the 506 endplate rims of section 3.11
are measured from the VerSe 2019 training release, the single spine of
section 3.7 from the VerSe 2019 validation release, and the search of
section 2.7 covers all six releases. The same
authors distribute every release under the same Creative Commons
Attribution-ShareAlike licence, and all of them require the three citations
given here (15-17); no image or mask from any release is redistributed, and
none is reproduced in any figure. Every
other quantity is generated by the phantoms in the accompanying repository.
The software is available at https://github.com/Institute-of-One/vertebra-xray-core
under the MIT licence, and the version used in this study, v0.1.0, is
archived at https://doi.org/10.5281/zenodo.22893478. Ten
scripts in that repository produce every number and every figure reported
here.

*Conflicts of Interest:* The author has completed the International Committee of Medical Journal
Editors (ICMJE) uniform
disclosure form, which accompanies this submission; the editorial office is
asked to insert the published link to it. The author is the representative of LISIT Co., Ltd.
(Tokyo, Japan) and Chief Executive Officer of TexelCraft OÜ. Institute of One
is the open-research initiative of LISIT Co., Ltd., which provides
institutional oversight and accountability for this work. The measurement core
described here is released under the MIT licence; the author has a commercial
interest in downstream products that may use it, including a graphical
application under development at LISIT Co., Ltd. That product is not required
to reproduce or to use any result in this paper, and no patient or customer
data were used at any point.

*Ethical Statement:* The authors are accountable for all aspects of the work in ensuring that questions related to the accuracy or integrity of any part of the work are appropriately investigated and resolved. This study analysed computational phantoms and
the publicly available VerSe collection of de-identified spine computed
tomography. No participants were recruited by the author, no identifiable data
were accessed, and no new human or animal data were generated, so no further
review board approval was sought and no consent could be obtained by the
author.

The approval for the underlying imaging exists and is held by the source
collection rather than by this study: VerSe's retrospective evaluation of
imaging data was approved by its local institutional review board and written
informed consent was waived under Proposal 27/19 S-SR, and the scans were
anonymised by conversion to NIfTI and defaced before release (16). The work
conformed to the Declaration of Helsinki as revised in 2013. No image from the
collection is reproduced in this article.

*Use of Artificial Intelligence:* A generative AI assistant (Claude,
Anthropic) supported software development and drafted portions of this
manuscript. All results were produced by executable code in the released
repository and were re-run and verified by the author, who takes full
responsibility for this work. The AI system is not an author and does not meet
authorship criteria.

---

## References

1. Cobb JR. Outline for the study of scoliosis. Instr Course Lect 1948;5:261-75.
2. Péloux J, Fauchet R, Faucon B, Stagnara P. Le plan d'élection pour l'examen radiologique des cypho-scolioses. Rev Chir Orthop Reparatrice Appar Mot 1965;51:517-24.
3. Stokes IAF; Scoliosis Research Society Working Group on 3-D Terminology of Spinal Deformity. Three-dimensional terminology of spinal deformity. Spine (Phila Pa 1976) 1994;19:236-48.
4. Wu HD, Chu WC, He CQ, Wong MS. Assessment of the plane of maximum curvature for patients with adolescent idiopathic scoliosis via computed tomography. Prosthet Orthot Int 2020;44:298-304.
5. Wu HD, He C, Chu WC, Wong MS. Estimation of plane of maximum curvature for the patients with adolescent idiopathic scoliosis via a purpose-design computational method. Eur Spine J 2021;30:668-75.
6. Główka P, Politarczyk W, Janusz P, Woźniak Ł, Kotwicki T. The method for measurement of the three-dimensional scoliosis angle from standard radiographs. BMC Musculoskelet Disord 2020;21:475.
7. Lechner R, Putzer D, Dammerer D, Liebensteiner M, Bach C, Thaler M. Comparison of two- and three-dimensional measurement of the Cobb angle in scoliosis. Int Orthop 2017;41:957-62.
8. Wang L, Xie C, Lin Y, Zhou HY, Chen K, Cheng D, et al. Evaluation and comparison of accurate automated spinal curvature estimation algorithms with spinal anterior-posterior X-ray images: the AASCE2019 challenge. Med Image Anal 2021;72:102115.
9. Dumas R, Le Bras A, Champain N, Savidan M, Mitton D, Kalifa G, Steib JP, de Guise JA, Skalli W. Validation of the relative 3D orientation of vertebrae reconstructed by bi-planar radiography. Med Eng Phys 2004;26:415-22.
10. Glaser DA, Doan J, Newton PO. Comparison of 3-dimensional spinal reconstruction accuracy: biplanar radiographs with EOS versus computed tomography. Spine (Phila Pa 1976) 2012;37:1391-7.
11. Nash CL Jr, Moe JH. A study of vertebral rotation. J Bone Joint Surg Am 1969;51:223-9.
12. Perdriolle R, Vidal J. Morphology of scoliosis: three-dimensional evolution. Orthopedics 1987;10:909-15.
13. Roussouly P, Gollogly S, Berthonnaud E, Dimnet J. Classification of the normal variation in the sagittal alignment of the human lumbar spine and pelvis in the standing position. Spine (Phila Pa 1976) 2005;30:346-53.
14. Segars WP, Sturgeon G, Mendonca S, Grimes J, Tsui BM. 4D XCAT phantom for multimodality imaging research. Med Phys 2010;37:4902-15.
15. Löffler MT, Sekuboyina A, Jacob A, Grau AL, Scharr A, El Husseini M, Kallweit M, Zimmer C, Baum T, Kirschke JS. A vertebral segmentation dataset with fracture grading. Radiol Artif Intell 2020;2:e190138.
16. Liebl H, Schinz D, Sekuboyina A, Malagutti L, Löffler MT, Bayat A, El Husseini M, Tetteh G, Grau K, Niederreiter E, Baum T, Wiestler B, Menze B, Braren R, Zimmer C, Kirschke JS. A computed tomography vertebral segmentation dataset with anatomical variations and multi-vendor scanner data. Sci Data 2021;8:284.
17. Sekuboyina A, Husseini ME, Bayat A, Löffler M, Liebl H, Li H, et al. VerSe: a vertebrae labelling and segmentation benchmark for multi-detector CT images. Med Image Anal 2021;73:102166.
18. Busscher I, Ploegmakers JJ, Verkerke GJ, Veldhuizen AG. Comparative anatomical dimensions of the complete human and porcine spine. Eur Spine J 2010;19:1104-14.
19. Noh SH, Lee G, Bae HJ, Han JY, Son SJ, Kim D, Park JY, Choi SK, Cho PG, Kim SH, Yuh WT, Lee SH, Park B, Kim KR, Kim KT, Ha Y. Deep learning method for precise landmark identification and structural assessment of whole-spine radiographs. Bioengineering (Basel) 2024;11:481.
20. Yeh YC, Weng CH, Huang YJ, Fu CJ, Tsai TT, Yeh CY. Deep learning approach for automatic landmark detection and alignment analysis in whole-spine lateral radiographs. Sci Rep 2021;11:7618.
21. Cina A, Bassani T, Panico M, Luca A, Masharawi Y, Brayda-Bruno M, Galbusera F. 2-step deep learning model for landmarks localization in spine radiographs. Sci Rep 2021;11:9482.
22. Chayer M, Phan P, Arnoux PJ, Aubin CÉ. Geometric foundations of measurement uncertainty and clinical relevance in radiographic spinal angle assessment. Spine Deform 2026. doi: 10.1007/s43390-026-01500-0.
23. Carman DL, Browne RH, Birch JG. Measurement of scoliosis and kyphosis radiographs. Intraobserver and interobserver variation. J Bone Joint Surg Am 1990;72:328-33.

---

## Figures

1. **`fig1_landmarks.png` — What a detector is being asked to place.** (a) a
   simulated frontal radiograph of the phantom; (b) the same with the
   landmarks overlaid, four corners per body in blue, the two pedicles in gold
   and the Cobb construction on the main curve; (c) the same spine in three
   dimensions with its measurement plane. All three panels are rendered from
   one phantom, so the pedicle shadows in the film and the pedicle landmarks
   drawn on it are the same points.
2. **`fig2_pedicles.png` — Two pedicle landmarks close the system.** (a)
   endplate-normal error against the axial rotation present, four corners
   alone versus plus pedicles at three localisation accuracies; (b) residual
   against pedicle localisation error, median and 90th percentile, against the
   no-pedicle baseline; (c) residual against error in the assumed pedicle
   geometry, with the observed anatomical spread shaded.
3. **`fig3_verse.png` — The coronal projection on 28 real spines.** (a)
   coronal against three-dimensional angle for all 70 cohort curves, coloured
   by the orientation of the measurement plane, with the identity line; the two
   open stars are the curves of the single spine of section 3.7, drawn so that
   the range beyond the cohort's largest curve can be seen and included in no
   statistic in this figure or anywhere in this paper; (b) distribution of the
   shortfall over the 70 cohort curves; (c) endplate-normal error against the
   axial rotation actually present, with the phantom prediction as an upper
   bound.
4. **`fig4_planes.png` — The angle depends on its plane.** (a) Cobb angle as a
   continuous function of the measurement plane's orientation for three
   curves, with the coronal reading marked as a circle and the maximum as a
   star; (b) the centreline seen from above with each curve's plane.
5. **`fig5_outline.png` — Corners or outline: which landmark is marked
   changes how much the unmeasured rotation costs.** (a) one elliptical rim
   projected onto the frontal detector with no axial rotation and with 30°,
   showing the material corners riding with the bone while the outline's
   extremal points slide over the surface; (b) the frontal tilt each
   convention reports as axial rotation is swept, for a circular rim and for
   rims of increasing width-to-depth ratio — the circular rim's outline tilt
   is exactly constant; (c) every measurable endplate rim in the release,
   plotted as its departure from the best-fit ellipse against its
   width-to-depth ratio, coloured by the error that rim gives under the
   outline convention.
6. **`fig6_axial_rotation.png` — Two ways unmeasured rotation corrupts the
   measurement.** (a) the orientation solve is biased; (b) cone-beam
   divergence, exactly harmless at zero rotation, is let in.
7. **`fig7_kyphosis.png` — A lateral film under-reads kyphosis**, against the
   size of the coronal curve.
8. **`fig8_uncertainty.png` — Where the spread in a Cobb angle comes from.**
   (a) interval width against corner localisation error; (b) decomposition
   into the endplate-line and end-vertebra terms, with end-vertebra stability
   on the right axis.

Only Figures 3 and 5c derive from patient data, and both plot measurements
rather than images. Every other figure, and panels 5a and 5b, are rendered
from the phantom of sections 2.5 and 2.6 and carry no patient data and no
third-party licence, so a reader can regenerate them from the repository
alone.

---

## Tables

Each table names the population it is aggregated over in its own caption,
because they differ: three are drawn on a phantom, four are pooled over
cohort curves or vertebrae, one takes the worst vertebra in each spine, and
one is a single patient pooled with nothing.

1. The three-dimensional quantities compared in this paper, and which of
   them a radiograph can be taken in.
2. Endplate-normal error with and without pedicles, over the anatomical range.
3. Normative pedicle geometry per level, from 394 vertebrae.
4. The four angle definitions compared on 70 real curves.
5. The same 70 curves stratified by the size of the coronal curve.
6. The two curves of the one spine above the cohort maximum.
7. Sensitivity to corner localisation error, worst vertebra per spine.
8. How wrong the normative pedicle table may be before it matters, including
   asymmetry between the two pedicles.
9. Error in the angle between two endplates with every landmark perturbed
   together, with and without pedicles.
10. The same as the landmark error becomes correlated.
11. Endplate-normal error under each landmark convention, over 506 real
    endplate rims, with a circular-rim control.

