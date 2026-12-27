"""Fetch only the segmentation masks and centroid annotations from a VerSe
release, without downloading the CT images.

The VerSe releases are distributed as single ZIP archives that bundle the raw
CT (``rawdata/``) together with the hand-corrected masks and centroid JSON
(``derivatives/``). The CT is 98% of the bytes and this package never reads
it: ``vertebra_xray_core.datasets.verse.find_samples`` globs for
``*_seg-vert_msk.nii.gz`` and attaches the sibling ``*_seg-subreg_ctd.json``.

The host (s3.bonescreen.de) answers byte-range requests, so the archive's
central directory can be read first and only the wanted members fetched. For
dataset-verse20test.zip that is roughly 300 MB instead of 14 GB.

    python fetch_verse_masks.py verse19validation --out D:/tmp/verse

Nothing here is specific to this study: it is a ZIP reader over HTTP.
"""

from __future__ import annotations

import argparse
import struct
import sys
import zlib
from pathlib import Path

import requests

BASE = "https://s3.bonescreen.de/public/VerSe-complete/dataset-{release}.zip"
UA = {"User-Agent": "verse-mask-fetch/1.0"}

#: The only members this package reads. The ``_snp.png`` previews are skipped.
WANTED_SUFFIXES = ("_seg-vert_msk.nii.gz", "_seg-subreg_ctd.json")

EOCD_SIG = b"PK\x05\x06"
EOCD64_LOCATOR_SIG = b"PK\x06\x07"
EOCD64_SIG = b"PK\x06\x06"
CEN_SIG = b"PK\x01\x02"


def _is_resource_fork(name: str) -> bool:
    """Whether a member is macOS archiver cruft rather than data.

    These releases were zipped on macOS, so every data file has a companion
    ``__MACOSX/.../._name`` resource fork whose name ends in exactly the same
    suffix. They are not NIfTI and not JSON; counting them doubles the
    apparent number of scans.
    """
    parts = Path(name).parts
    return "__MACOSX" in parts or Path(name).name.startswith("._")


class RemoteFile:
    """A file on an HTTP server that answers Range requests."""

    def __init__(self, url: str) -> None:
        self.url = url
        self.session = requests.Session()
        self.session.headers.update(UA)
        head = self.session.head(url, allow_redirects=True, timeout=60)
        head.raise_for_status()
        if head.headers.get("Accept-Ranges", "").lower() != "bytes":
            raise RuntimeError(f"{url}: server does not advertise byte ranges")
        self.size = int(head.headers["Content-Length"])

    def read(self, offset: int, length: int) -> bytes:
        if length <= 0:
            return b""
        end = min(offset + length - 1, self.size - 1)
        headers = {"Range": f"bytes={offset}-{end}"}
        response = self.session.get(self.url, headers=headers, timeout=300)
        response.raise_for_status()
        if response.status_code != 206:
            raise RuntimeError(f"{self.url}: expected 206, got {response.status_code}")
        data = response.content
        if len(data) != end - offset + 1:
            raise RuntimeError(
                f"{self.url}: asked for {end - offset + 1} bytes at {offset}, got {len(data)}"
            )
        return data


def _find_central_directory(remote: RemoteFile) -> tuple[int, int, int]:
    """Return (offset, size, entry count) of the central directory."""
    tail_len = min(128 * 1024, remote.size)
    tail = remote.read(remote.size - tail_len, tail_len)
    eocd = tail.rfind(EOCD_SIG)
    if eocd < 0:
        raise RuntimeError("no end-of-central-directory record in the last 128 KiB")
    _, count, cd_size, cd_offset = struct.unpack_from("<HHII", tail, eocd + 8)

    # ZIP64: every release above 4 GiB uses it, and the 32-bit fields are then
    # sentinels. The locator sits immediately before the EOCD.
    locator = tail.rfind(EOCD64_LOCATOR_SIG, 0, eocd)
    if locator >= 0 and (
        cd_offset == 0xFFFFFFFF or cd_size == 0xFFFFFFFF or count == 0xFFFF
    ):
        (eocd64_offset,) = struct.unpack_from("<Q", tail, locator + 8)
        block = remote.read(eocd64_offset, 56)
        if not block.startswith(EOCD64_SIG):
            raise RuntimeError("ZIP64 locator does not point at a ZIP64 EOCD record")
        count, cd_size, cd_offset = struct.unpack_from("<QQQ", block, 32)
    return int(cd_offset), int(cd_size), int(count)


def _zip64_extra(extra: bytes, want: int) -> list[int]:
    """Values from the ZIP64 extended-information extra field, in order."""
    pos = 0
    while pos + 4 <= len(extra):
        header_id, size = struct.unpack_from("<HH", extra, pos)
        body = extra[pos + 4 : pos + 4 + size]
        pos += 4 + size
        if header_id == 0x0001:
            n = min(want, len(body) // 8)
            return list(struct.unpack_from("<" + "Q" * n, body, 0))
    return []


def list_members(remote: RemoteFile) -> list[dict]:
    """Parse the central directory and return the members we want."""
    cd_offset, cd_size, count = _find_central_directory(remote)
    cd = remote.read(cd_offset, cd_size)

    members: list[dict] = []
    pos = 0
    seen = 0
    while pos + 46 <= len(cd) and seen < count:
        if cd[pos : pos + 4] != CEN_SIG:
            raise RuntimeError(f"central directory entry {seen} has a bad signature")
        (
            method,
            comp_size,
            uncomp_size,
            name_len,
            extra_len,
            comment_len,
            local_offset,
        ) = struct.unpack_from("<H8xIIHHH8xI", cd, pos + 10)
        name = cd[pos + 46 : pos + 46 + name_len].decode("utf-8", "replace")
        extra = cd[pos + 46 + name_len : pos + 46 + name_len + extra_len]
        pos += 46 + name_len + extra_len + comment_len
        seen += 1

        if 0xFFFFFFFF in (uncomp_size, comp_size, local_offset):
            # The ZIP64 field carries, in this order, only the values that
            # were replaced by a sentinel.
            values = _zip64_extra(extra, 3)
            it = iter(values)
            if uncomp_size == 0xFFFFFFFF:
                uncomp_size = next(it, uncomp_size)
            if comp_size == 0xFFFFFFFF:
                comp_size = next(it, comp_size)
            if local_offset == 0xFFFFFFFF:
                local_offset = next(it, local_offset)

        if name.endswith(WANTED_SUFFIXES) and not _is_resource_fork(name):
            members.append(
                {
                    "name": name,
                    "method": method,
                    "comp_size": int(comp_size),
                    "uncomp_size": int(uncomp_size),
                    "local_offset": int(local_offset),
                }
            )
    if seen != count:
        raise RuntimeError(f"read {seen} central directory entries, header said {count}")
    return members


def fetch(remote: RemoteFile, member: dict, out_root: Path) -> Path:
    """Fetch one member and write it under ``out_root``."""
    header = remote.read(member["local_offset"], 30)
    if header[:4] != b"PK\x03\x04":
        raise RuntimeError(f"{member['name']}: bad local header signature")
    name_len, extra_len = struct.unpack_from("<HH", header, 26)
    data_offset = member["local_offset"] + 30 + name_len + extra_len
    raw = remote.read(data_offset, member["comp_size"])

    if member["method"] == 0:
        payload = raw
    elif member["method"] == 8:
        payload = zlib.decompress(raw, -15)
    else:
        raise RuntimeError(f"{member['name']}: unsupported compression {member['method']}")
    if len(payload) != member["uncomp_size"]:
        raise RuntimeError(
            f"{member['name']}: {len(payload)} bytes after inflate, "
            f"central directory said {member['uncomp_size']}"
        )

    # Member names are attacker-controlled in general; refuse anything that
    # would escape the output directory.
    relative = Path(member["name"])
    if relative.is_absolute() or ".." in relative.parts:
        raise RuntimeError(f"{member['name']}: unsafe member name")
    target = out_root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "release",
        help="release name, e.g. verse19validation, verse20training",
    )
    parser.add_argument("--out", required=True, help="directory to write the release into")
    parser.add_argument("--list-only", action="store_true", help="report sizes, fetch nothing")
    parser.add_argument(
        "--snapshots",
        action="store_true",
        help="also fetch the dataset's own _seg-vert_snp.png previews, so a candidate "
        "scan can be looked at rather than trusted",
    )
    parser.add_argument(
        "--only",
        default=None,
        help="fetch only members whose name contains this (e.g. a subject id)",
    )
    args = parser.parse_args(argv)

    if args.snapshots:
        global WANTED_SUFFIXES
        WANTED_SUFFIXES = WANTED_SUFFIXES + ("_seg-vert_snp.png",)

    url = BASE.format(release=args.release)
    remote = RemoteFile(url)
    print(f"{url}\n  archive {remote.size / 1e9:.2f} GB", flush=True)

    members = list_members(remote)
    if args.only:
        members = [m for m in members if args.only in m["name"]]
    total = sum(m["comp_size"] for m in members)
    masks = sum(1 for m in members if m["name"].endswith("_seg-vert_msk.nii.gz"))
    print(
        f"  {len(members)} wanted members ({masks} masks), "
        f"{total / 1e6:.0f} MB to fetch "
        f"({100 * total / remote.size:.1f}% of the archive)",
        flush=True,
    )
    if args.list_only:
        return 0

    out_root = Path(args.out) / f"dataset-{args.release}"
    for done, member in enumerate(members, 1):
        fetch(remote, member, out_root)
        if done % 25 == 0 or done == len(members):
            print(f"  {done}/{len(members)}", flush=True)
    print(f"  wrote {out_root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
