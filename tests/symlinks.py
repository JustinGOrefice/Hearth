"""Making symbolic links in tests, for test files that need them."""

from pathlib import Path

import pytest


def make_symlink(
    link: Path, target: Path, *, target_is_directory: bool = False
) -> None:
    """Make link point at target, or skip the test where Windows refuses.

    Windows lets an account make a symbolic link only as an administrator or
    with Developer Mode on (#215). CI's runner is an administrator, so CI
    runs every test that makes one. Any other error fails the test: a link
    that could not be made for another reason is a fault to see, not a skip
    (#235).
    """
    try:
        link.symlink_to(target, target_is_directory=target_is_directory)
    except OSError as exc:
        if getattr(exc, "winerror", None) != 1314:  # ERROR_PRIVILEGE_NOT_HELD
            raise
        pytest.skip("this account cannot make symlinks")
