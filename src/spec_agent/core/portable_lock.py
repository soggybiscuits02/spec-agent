"""Small cross-platform inter-process lock and private-mode helpers."""

from __future__ import annotations

import os
import stat
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


def set_private_file_mode(descriptor: int) -> None:
    """Apply POSIX owner-only mode where the platform supports it.

    Windows uses inherited directory ACLs; ``os.chmod`` does not provide a
    portable POSIX permission model there and is intentionally not presented
    as equivalent to an ACL restriction.
    """
    fchmod = getattr(os, "fchmod", None)
    if callable(fchmod):
        fchmod(descriptor, stat.S_IRUSR | stat.S_IWUSR)


@contextmanager
def interprocess_lock(lock_path: str | Path) -> Iterator[None]:
    """Lock a one-byte sidecar file with POSIX flock or Windows msvcrt."""
    path = Path(lock_path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    set_private_file_mode(descriptor)
    try:
        if os.name == "nt":
            import msvcrt

            if os.fstat(descriptor).st_size == 0:
                os.write(descriptor, b"\0")
                os.fsync(descriptor)
            os.lseek(descriptor, 0, os.SEEK_SET)
            msvcrt.locking(descriptor, msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                os.lseek(descriptor, 0, os.SEEK_SET)
                msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(descriptor, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(descriptor, fcntl.LOCK_UN)
    finally:
        os.close(descriptor)


def fsync_parent_directory(path: str | Path) -> None:
    """Persist a rename on POSIX; Windows does not expose directory fsync."""
    if os.name == "nt":
        return
    descriptor = os.open(Path(path), os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
