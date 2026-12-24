"""Path safety helpers (stage 1, S1-05).

Five layers, all required:
  1. Input rejection before joining (absolute / drive / UNC / ':' ADS / NUL).
  2. Real-path resolution on both sides + normcase is_relative_to comparison.
  3. Symlinked directories are never descended into (see iter_files_no_reparse_dir);
     symlinked files are resolved + checked individually.
  4. TOCTOU: open first, take the final path from the handle
     (Windows GetFinalPathNameByHandle via ctypes), re-verify under the
     resolved root, only then read. Failure closes the handle and raises.
  5. Reparse Points: detected via os.lstat(p).st_file_attributes & 0x400.
     Directory reparse points (symlink dirs, Junctions) are never descended
     into; file reparse points resolve + check; unmaterialized cloud files
     are reported as needs_download, never downloaded.

Only resolve_in_root / reject_bad_rel are used by main.py; the traversal and
open helpers are used by ingest.py / worker.py.
"""
from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterator

FILE_ATTRIBUTE_REPARSE_POINT = 0x400
FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS = 0x400000
# IO_REPARSE_TAG_* values (Windows). Cloud tags live in the 0x9000xxxx range.
TAG_SYMLINK = 0xA000000C
TAG_MOUNT_POINT = 0xA0000003  # Junction
CLOUD_TAGS = {
    0x9000001A, 0x9000101A, 0x9000201A, 0x9000301A,
    0x9000401A, 0x9000501A, 0x9000601A, 0x9000701A,
}

_DRIVE_RE = re.compile(r"^[A-Za-z]:")


def reject_bad_rel(rel: str) -> None:
    """Layer 1: reject inputs that must never be joined to a root.

    Raises ValueError on: absolute paths, drive letters (C:...), UNC
    (\\\\server\\share), any ':' (NTFS ADS, e.g. file:stream), NUL bytes.
    An empty rel is allowed (it denotes the root itself, used by browse).
    """
    if not isinstance(rel, str):
        raise ValueError(f"路径必须为字符串: {rel!r}")
    if "\x00" in rel:
        raise ValueError("路径含 NUL 字符")
    if ":" in rel:
        raise ValueError(f"路径含 ':'（盘符或 ADS）: {rel!r}")
    if rel.startswith("\\\\"):
        raise ValueError(f"UNC 路径不允许: {rel!r}")
    if _DRIVE_RE.match(rel):
        raise ValueError(f"带盘符的路径不允许: {rel!r}")
    if Path(rel).is_absolute():
        raise ValueError(f"绝对路径不允许: {rel!r}")


def resolve_in_root(root: str | Path, rel: str) -> Path:
    """Layer 2: resolve root (strict) and target, compare with normcase.

    Returns the resolved target Path. Raises ValueError if the resolved
    target escapes the resolved root. Raises FileNotFoundError if the root
    does not exist (strict resolution).
    """
    reject_bad_rel(rel)
    root_path = Path(root).resolve(strict=True)
    target = (root_path / rel).resolve() if rel else root_path
    if os.path.normcase(str(target)) == os.path.normcase(str(root_path)):
        return target
    # is_relative_to exists on Python 3.9+; normcase handles Windows
    # case-insensitivity and slash direction before the comparison.
    rel_to_root = Path(os.path.normcase(str(target))).is_relative_to(
        Path(os.path.normcase(str(root_path)))
    )
    if not rel_to_root:
        raise ValueError(f"路径越界: {rel!r} 不在根目录 {root_path} 内")
    return target


def _lstat_attrs(p: Path) -> tuple[int, int | None]:
    """Return (st_file_attributes, st_reparse_tag) via lstat; (0, None) if unavailable."""
    try:
        st = os.lstat(p)
    except OSError:
        return 0, None
    attrs = int(getattr(st, "st_file_attributes", 0) or 0)
    tag = getattr(st, "st_reparse_tag", None)
    return attrs, (int(tag) if tag is not None else None)


def is_reparse_point(p: Path) -> bool:
    """Layer 5 detection: FILE_ATTRIBUTE_REPARSE_POINT (0x400)."""
    if sys.platform == "win32":
        attrs, _ = _lstat_attrs(p)
        return bool(attrs & FILE_ATTRIBUTE_REPARSE_POINT)
    return p.is_symlink()


def reparse_tag(p: Path) -> int | None:
    """Reparse tag if available, else None (then treat as a generic reparse point)."""
    _, tag = _lstat_attrs(p)
    return tag


def is_cloud_unmaterialized(p: Path) -> bool:
    """True if this is an unmaterialized cloud file (e.g. OneDrive online-only).

    Detected by a cloud reparse tag, or by FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS.
    Such files are skipped and recorded as needs_download; never downloaded.
    """
    attrs, tag = _lstat_attrs(p)
    if tag is not None and tag in CLOUD_TAGS:
        return True
    if attrs & FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS:
        return True
    return False


def final_path_from_handle(f: BinaryIO) -> Path:
    """Layer 4 (Windows): GetFinalPathNameByHandleW via ctypes.

    Returns the final (normalized, long) path of the open handle, with the
    leading \\\\?\\ prefix stripped. On non-Windows, falls back to
    os.path.realpath of the file name.
    """
    if sys.platform != "win32":
        name = getattr(f, "name", None)
        if name is None:
            raise ValueError("无法取句柄最终路径: 文件对象无 name")
        return Path(os.path.realpath(name))
    import ctypes
    import msvcrt

    handle = msvcrt.get_osfhandle(f.fileno())
    kernel32 = ctypes.windll.kernel32
    buf = ctypes.create_unicode_buffer(32768)
    n = kernel32.GetFinalPathNameByHandleW(
        ctypes.c_void_p(handle), buf, 32768, 0
    )
    if n == 0 or n >= 32768:
        raise OSError("GetFinalPathNameByHandle 失败")
    text = buf.value
    if text.startswith("\\\\?\\"):
        text = text[4:]
    return Path(text)


def open_verified(root: str | Path, rel: str) -> BinaryIO:
    """Layer 4: open the file, verify the handle's final path, then return it.

    Steps: resolve + check (layer 2) -> open in binary -> final path from
    handle -> re-verify under the resolved root -> return the open handle.
    Any failure closes the handle and raises (nothing is read).
    """
    root_path = Path(root).resolve(strict=True)
    target = resolve_in_root(root_path, rel)
    f = open(target, "rb")
    try:
        final = final_path_from_handle(f)
        if os.path.normcase(str(final)) == os.path.normcase(str(root_path)):
            return f
        if not Path(os.path.normcase(str(final))).is_relative_to(
            Path(os.path.normcase(str(root_path)))
        ):
            raise ValueError(f"句柄最终路径越界: {final} 不在根目录 {root_path} 内")
        return f
    except Exception:
        try:
            f.close()
        except Exception:
            pass
        raise


def open_verified_with_path(root: str | Path, rel: str) -> tuple[BinaryIO, Path]:
    """Like open_verified, but also returns the handle's final (real) path.

    The caller hashes/reads from the handle and hands final_path to the
    parser: opening the real target path directly cannot be redirected by
    flipping the symlink afterwards.
    """
    f = open_verified(root, rel)
    try:
        return f, final_path_from_handle(f)
    except Exception:
        try:
            f.close()
        except Exception:
            pass
        raise


@dataclass
class ScanEntry:
    """One entry yielded by iter_files_no_reparse_dir."""
    path: Path
    kind: str  # 'file' | 'reparse_file' | 'needs_download' | 'skipped_dir'
    reparse_tag: int | None = None


def iter_files_no_reparse_dir(root: str | Path) -> Iterator[ScanEntry]:
    """Walk root without descending into symlinked / reparse-point directories.

    Yields ScanEntry for every regular file found, plus one entry per skipped
    directory reparse point (kind='skipped_dir') and per unmaterialized cloud
    file (kind='needs_download'). File reparse points are yielded as
    kind='reparse_file' (the caller resolves + checks each one).
    """
    root_path = Path(root).resolve(strict=True)
    stack = [root_path]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                entries = sorted(it, key=lambda e: e.name)
        except OSError:
            continue
        for entry in entries:
            try:
                p = Path(entry.path)
                # Reparse points MUST be checked first: DirEntry.is_dir /
                # is_file with follow_symlinks=False both return False for
                # a symlink (to a dir AND to a file), so a symlink would
                # otherwise fall through to "other types" and be silently
                # ignored instead of reported as skipped_dir/reparse_file.
                if is_reparse_point(p) or entry.is_symlink():
                    if entry.is_dir(follow_symlinks=True):
                        yield ScanEntry(p, "skipped_dir", reparse_tag(p))
                    elif is_cloud_unmaterialized(p):
                        yield ScanEntry(p, "needs_download", reparse_tag(p))
                    else:
                        yield ScanEntry(p, "reparse_file", reparse_tag(p))
                    continue
                if entry.is_dir(follow_symlinks=False):
                    stack.append(p)
                elif entry.is_file(follow_symlinks=False):
                    yield ScanEntry(p, "file", None)
                # Other types (sockets, fifos, ...) are ignored silently:
                # they are not documents and cannot be ingested.
            except OSError:
                continue
