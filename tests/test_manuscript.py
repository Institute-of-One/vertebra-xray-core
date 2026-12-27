"""The manuscript's typed tables must agree with the package they describe.

Most numbers in the paper are printed by a script and copied once. The
normative pedicle table is different: it is a constant in the package and also
a table in section 3.4, typed out. The two drifted -- four values, after the
constants were synced to what ``tools/normative_pedicles.py`` measures -- and
nothing caught it until the .docx was read by eye on submission day.

So it is checked here instead.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from vertebra_xray_core.pedicles import NORMATIVE_PEDICLES_BY_LEVEL

MANUSCRIPT = Path(__file__).resolve().parents[1] / "paper" / "qims_manuscript.md"


def _row(table: str, name: str) -> list[str]:
    for line in table.splitlines():
        if line.startswith(f"| {name} "):
            return [cell.strip() for cell in line.strip("|").split("|")][1:]
    raise AssertionError(f"no {name!r} row in the pedicle table")


@pytest.mark.skipif(not MANUSCRIPT.exists(), reason="manuscript not in this checkout")
def test_section_3_4_pedicle_table_matches_the_package() -> None:
    text = MANUSCRIPT.read_text(encoding="utf-8")
    match = re.search(r"^\| level \|.*?(?=\n\n)", text, re.MULTILINE | re.DOTALL)
    assert match, "the pedicle table in section 3.4 has moved or changed shape"
    table = match.group(0)

    levels = _row(table, "level")
    separations = _row(table, "half-separation (mm)")
    offsets = _row(table, "posterior offset (mm)")
    assert len(levels) == len(separations) == len(offsets)

    for level, separation, offset in zip(levels, separations, offsets, strict=True):
        shipped = NORMATIVE_PEDICLES_BY_LEVEL[level]
        assert separation == f"{shipped.half_separation:.1f}", (
            f"{level} half-separation: manuscript says {separation}, "
            f"the package says {shipped.half_separation:.1f}"
        )
        assert offset == f"{shipped.posterior_offset:.1f}", (
            f"{level} posterior offset: manuscript says {offset}, "
            f"the package says {shipped.posterior_offset:.1f}"
        )


@pytest.mark.skipif(not MANUSCRIPT.exists(), reason="manuscript not in this checkout")
def test_every_reference_is_cited_and_numbered_consecutively() -> None:
    """Vancouver numbering is in order of first appearance, with no gaps.

    A reference that is listed but never cited, or a citation to a number that
    does not exist, is the kind of thing a copy-editor finds and an author
    does not.
    """
    text = MANUSCRIPT.read_text(encoding="utf-8")
    body, _, tail = text.partition("## References")
    assert tail, "no reference list"
    # The list runs to the next top-level heading; Figures and Tables follow it
    # and are numbered lists of their own.
    references = re.split(r"^## ", tail, maxsplit=1, flags=re.MULTILINE)[0]

    listed = [int(n) for n in re.findall(r"^(\d+)\. ", references, re.MULTILINE)]
    assert listed == list(range(1, len(listed) + 1)), f"reference list is not consecutive: {listed}"

    cited: set[int] = set()
    for group in re.findall(r"\((\d+(?:,\d+)*)\)", body):
        cited.update(int(n) for n in group.split(","))

    assert not cited - set(listed), f"cited but not listed: {sorted(cited - set(listed))}"
    assert not set(listed) - cited, f"listed but never cited: {sorted(set(listed) - cited)}"


@pytest.mark.skipif(not MANUSCRIPT.exists(), reason="manuscript not in this checkout")
def test_every_figure_and_table_is_cited_in_the_text() -> None:
    """Each numbered figure and table is called out somewhere in the body.

    The QIMS editorial office returned this manuscript after submission because
    Figure 4 and Table 3 appeared in the caption lists and nowhere in the text.
    A reference that is listed and never cited was already checked; a figure was
    not, which is the same defect in a different list.
    """
    text = MANUSCRIPT.read_text(encoding="utf-8")
    body, _, tail = text.partition("## Figures")
    assert tail, "no figure list"

    for kind, heading in (("Figure", "## Figures"), ("Table", "## Tables")):
        listing = text.partition(heading)[2]
        listing = re.split(r"^## ", listing, maxsplit=1, flags=re.MULTILINE)[0]
        numbered = [int(n) for n in re.findall(r"^(\d+)\. ", listing, re.MULTILINE)]
        assert numbered == list(range(1, len(numbered) + 1)), (
            f"the {kind.lower()} list is not consecutive: {numbered}"
        )

        # A callout may be bare ("Figure 6."), parenthesised ("(Figure 5)"), or carry a
        # panel letter ("Figure 2a"); none of those forms may be the caption list itself.
        cited = {int(n) for n in re.findall(rf"\b{kind} (\d+)[a-z]?\b", body)}
        missing = sorted(set(numbered) - cited)
        assert not missing, f"{kind}s listed but never cited in the text: {missing}"

        first = [int(m.group(1)) for m in re.finditer(rf"\b{kind} (\d+)[a-z]?\b", body)]
        order: list[int] = []
        for number in first:
            if number not in order:
                order.append(number)
        assert order == sorted(order), f"{kind}s are first mentioned out of order: {order}"


TOOLS = Path(__file__).resolve().parents[1] / "tools"
WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "ci.yml"

# The two figures that cannot be drawn without the VerSe collection, which is
# not redistributed and is therefore not available to continuous integration.
NEEDS_THE_COLLECTION = {"fig3_verse.png", "fig5_outline.png"}


def _figure_files_in_the_manuscript() -> dict[int, str]:
    """The figure list's entries, as {number: filename}."""
    listing = MANUSCRIPT.read_text(encoding="utf-8").partition("## Figures")[2]
    listing = re.split(r"^## ", listing, maxsplit=1, flags=re.MULTILINE)[0]
    found = re.findall(r"^(\d+)\. \*\*`(fig\d+_[a-z_]+\.png)`", listing, re.MULTILINE)
    return {int(number): name for number, name in found}


@pytest.mark.skipif(not MANUSCRIPT.exists(), reason="manuscript not in this checkout")
def test_each_figure_file_is_written_by_a_script_and_numbered_to_match() -> None:
    """The figure list, the generators and the file names agree.

    Renumbering the figures renamed four files. The names live in three places
    -- the manuscript's figure list, the script that writes them, and the
    continuous-integration step that checks they were written -- and only the
    first two were changed, so the build went red on a check nobody had run
    locally.
    """
    figures = _figure_files_in_the_manuscript()
    assert figures, "no figure files found in the figure list"

    for number, name in figures.items():
        assert name.startswith(f"fig{number}_"), (
            f"figure {number} is listed as {name}, whose name carries another number"
        )

    written = ""
    for script in sorted(TOOLS.glob("make_*.py")):
        written += script.read_text(encoding="utf-8")
    for name in figures.values():
        assert name in written, f"{name} is in the figure list but no tools/make_*.py writes it"


@pytest.mark.skipif(
    not (MANUSCRIPT.exists() and WORKFLOW.exists()),
    reason="manuscript or workflow not in this checkout",
)
def test_continuous_integration_checks_every_phantom_figure() -> None:
    """CI must name exactly the figures it can draw -- no more, no fewer."""
    expected = {
        name
        for name in _figure_files_in_the_manuscript().values()
        if name not in NEEDS_THE_COLLECTION
    }
    workflow = WORKFLOW.read_text(encoding="utf-8")
    checked = {f"{stem}.png" for stem in re.findall(r"\b(fig\d+_[a-z_]+)\b", workflow)}
    assert checked == expected, (
        f"the figures job checks {sorted(checked)}; the manuscript's phantom "
        f"figures are {sorted(expected)}"
    )
