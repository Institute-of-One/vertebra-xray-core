"""Convert the manuscript, title page and cover letter to .docx for submission.

AME's portal takes Word, not Markdown. Nothing is retyped: the .docx files are
built from the Markdown that is under version control, so the submitted text
and the text the repository shows are the same text.

    python paper/build_docx.py

Pandoc is reached through pypandoc. It does not emit line or page numbers, and
it does not number figures in Word output; the figure legends here are a
numbered list written by hand, so that does not bite. Figures are uploaded as
separate files and are not embedded.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import docx
import pypandoc
from docx.oxml.ns import qn

HERE = Path(__file__).resolve().parent
TARGETS = ("qims_manuscript", "qims_manuscript_masked", "title_page", "cover_letter")

CAPTION = re.compile(r"^Table \d+\.")


def _no_fixed_widths(table) -> None:
    """Let Word size the columns to their contents.

    Pandoc writes the column widths implied by the dashes in the Markdown
    pipe table, which has nothing to do with how wide the text actually is.
    On the normative-pedicle table that squeezed the row labels into a
    column narrow enough to break "posterior" across two lines as "posteri
    / or". Clearing the widths and asking for autofit lets Word measure.
    """
    tbl_pr = table._tbl.tblPr
    for layout in tbl_pr.findall(qn("w:tblLayout")):
        tbl_pr.remove(layout)
    layout = tbl_pr.makeelement(qn("w:tblLayout"), {qn("w:type"): "autofit"})
    tbl_pr.append(layout)
    for width in table._tbl.iter(qn("w:tcW")):
        width.set(qn("w:w"), "0")
        width.set(qn("w:type"), "auto")
    grid = table._tbl.find(qn("w:tblGrid"))
    if grid is not None:
        for col in grid.findall(qn("w:gridCol")):
            col.set(qn("w:w"), "0")


def _keep_with_next(paragraph_element) -> None:
    p_pr = paragraph_element.find(qn("w:pPr"))
    if p_pr is None:
        p_pr = paragraph_element.makeelement(qn("w:pPr"), {})
        paragraph_element.insert(0, p_pr)
    for tag in ("w:keepNext", "w:keepLines"):
        if p_pr.find(qn(tag)) is None:
            p_pr.append(p_pr.makeelement(qn(tag), {}))


def _keep_rows_whole(table) -> None:
    """Keep a table on one page, rather than merely keeping each row whole.

    `cantSplit` stops a single row being torn in half, but Word will still
    break a table between two rows, which is the defect the journal's own
    rule names. Marking every paragraph in every row but the last as
    "keep with next" chains the rows together, so a table that does not fit
    in what is left of a page moves to the next page entire.
    """
    rows = table.rows
    for row in rows:
        tr_pr = row._tr.get_or_add_trPr()
        if tr_pr.find(qn("w:cantSplit")) is None:
            tr_pr.append(tr_pr.makeelement(qn("w:cantSplit"), {}))
    for row in rows[:-1]:
        for paragraph in row._tr.iter(qn("w:p")):
            _keep_with_next(paragraph)
    if rows:
        header = rows[0]._tr.get_or_add_trPr()
        if header.find(qn("w:tblHeader")) is None:
            header.append(header.makeelement(qn("w:tblHeader"), {}))


def _keep_caption_with_table(document) -> int:
    """Bind every "Table N." paragraph to what follows it.

    The journal's own layout rule, and the one this repository keeps
    tripping over, is that a caption must not be separated from its table,
    and a caption must not itself straddle a page break.
    """
    bound = 0
    body = document.element.body
    children = list(body)
    for index, element in enumerate(children):
        if element.tag != qn("w:p"):
            continue
        following = children[index + 1] if index + 1 < len(children) else None
        text = "".join(element.itertext())
        if (following is not None and following.tag == qn("w:tbl")) or CAPTION.match(text):
            _keep_with_next(element)
            bound += 1
    return bound


def _keep_closing_whole(document, marker: str = "Yours sincerely") -> int:
    """Stop Word breaking a letter between its closing and its signature.

    Everything from the closing salutation to the end gets keepNext and
    keepLines, so the block moves to the next page as one piece instead of
    leaving the name stranded on a page of its own.
    """
    paragraphs = document.paragraphs
    start = next(
        (i for i, p in enumerate(paragraphs) if p.text.strip().startswith(marker)),
        None,
    )
    if start is None:
        return 0
    for paragraph in paragraphs[start:]:
        _keep_with_next(paragraph._p)
    return len(paragraphs) - start


def tidy_layout(path: Path) -> tuple[int, int]:
    """Apply the layout rules pandoc does not know about, in place."""
    document = docx.Document(str(path))
    for table in document.tables:
        _no_fixed_widths(table)
        _keep_rows_whole(table)
    bound = _keep_caption_with_table(document)
    bound += _keep_closing_whole(document)
    document.save(str(path))
    return len(document.tables), bound


def build(stem: str) -> Path:
    source = HERE / f"{stem}.md"
    if not source.exists():
        raise SystemExit(f"missing {source}")
    out = HERE / f"{stem}.docx"
    pypandoc.convert_file(
        str(source),
        "docx",
        format="markdown+pipe_tables+yaml_metadata_block",
        outputfile=str(out),
        extra_args=["--standalone"],
    )
    tables, bound = tidy_layout(out)
    if tables:
        print(f"    {tables} tables made unsplittable, {bound} paragraphs kept with next")
    return out


def main() -> int:
    print(f"pandoc {pypandoc.get_pandoc_version()}")
    for stem in TARGETS:
        out = build(stem)
        print(f"  wrote {out.name}  ({out.stat().st_size:,} bytes)")

    remaining = []
    for stem in TARGETS:
        text = (HERE / f"{stem}.md").read_text(encoding="utf-8")
        remaining += [
            f"{stem}.md:{i}" for i, line in enumerate(text.splitlines(), 1) if "TBC" in line
        ]
    if remaining:
        print("\nPlaceholders still in the source, and therefore in the .docx:")
        for where in remaining:
            print(f"  {where}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
