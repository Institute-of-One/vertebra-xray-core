"""Produce the annotated (tracked-changes) manuscript the journal asks for.

QIMS requires both an annotated version and a clean version of a revision,
and reviews double-anonymously, so the revision marks must not carry the
author's name. build_docx.py writes the clean version from the Markdown
under version control; this script produces the annotated one by asking Word
to compare the submitted document against it, with the revision author set
to a neutral string.

Word is driven through a private instance created with DispatchEx, so a copy
of Word the user already has open is never touched, and only this script's
own instance is closed at the end.

    python paper/build_tracked_docx.py \
        --old paper/submitted/qims_r1/submitted_masked.docx \
        --new paper/qims_manuscript_masked.docx \
        --out paper/submitted/qims_r1/qims_manuscript_annotated.docx

After it runs, check the result with verify_docs.py and look at every page.
A comparison can leave a table split across a page break where neither input
had one.
"""

from __future__ import annotations

import argparse
from pathlib import Path

WD_COMPARE_TARGET_NEW = 2
WD_GRANULARITY_WORD = 1
WD_DO_NOT_SAVE_CHANGES = 0
WD_FORMAT_DOCX = 16

ANONYMOUS = "Author"


def compare(old: Path, new: Path, out: Path, author: str = ANONYMOUS) -> None:
    import win32com.client

    word = win32com.client.DispatchEx("Word.Application")
    try:
        word.Visible = False
        word.DisplayAlerts = False
        # The name Word stamps on every revision mark. Set it before the
        # comparison, not after: the marks take the value in force at the
        # moment they are created.
        word.UserName = author
        word.UserInitials = "A"

        original = word.Documents.Open(str(old.resolve()), ReadOnly=True)
        revised = word.Documents.Open(str(new.resolve()), ReadOnly=True)
        try:
            result = word.CompareDocuments(
                OriginalDocument=original,
                RevisedDocument=revised,
                Destination=WD_COMPARE_TARGET_NEW,
                Granularity=WD_GRANULARITY_WORD,
                # False on purpose. The clean build sets "keep with next"
                # on captions and table rows so that no table is torn
                # across a page; with formatting comparison on, every one
                # of those shows up as a revision mark and buries the text
                # changes the reviewers need to read.
                CompareFormatting=False,
                CompareCaseChanges=True,
                CompareWhitespace=True,
                CompareTables=True,
                CompareHeaders=True,
                CompareFootnotes=True,
                CompareTextboxes=True,
                CompareFields=True,
                CompareComments=True,
                CompareMoves=True,
                RevisedAuthor=author,
                IgnoreAllComparisonWarnings=True,
            )
            out.parent.mkdir(parents=True, exist_ok=True)
            result.SaveAs2(str(out.resolve()), FileFormat=WD_FORMAT_DOCX)
            revisions = result.Revisions.Count
            authors = sorted({r.Author for r in result.Revisions})
            result.Close(WD_DO_NOT_SAVE_CHANGES)
        finally:
            original.Close(WD_DO_NOT_SAVE_CHANGES)
            revised.Close(WD_DO_NOT_SAVE_CHANGES)
    finally:
        word.Quit()

    print(f"wrote {out}")
    print(f"  {revisions} tracked revisions")
    print(f"  revision authors: {authors}")
    if any(a != author for a in authors):
        raise SystemExit(
            "a revision mark carries a name other than the neutral one; "
            "the file is NOT safe to upload to a double-anonymous review"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", required=True, type=Path)
    parser.add_argument("--new", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--author", default=ANONYMOUS)
    args = parser.parse_args()
    for path in (args.old, args.new):
        if not path.exists():
            raise SystemExit(f"missing {path}")
    compare(args.old, args.new, args.out, args.author)


if __name__ == "__main__":
    main()
