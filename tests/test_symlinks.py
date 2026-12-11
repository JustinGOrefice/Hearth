"""The tests' helper for symbolic links skips only where Windows refuses them."""

from pathlib import Path

import pytest

from .symlinks import make_symlink


def refuse(exc: OSError, monkeypatch: pytest.MonkeyPatch) -> None:
    def symlink_to(self: Path, target: Path, target_is_directory: bool = False) -> None:
        raise exc

    monkeypatch.setattr(Path, "symlink_to", symlink_to)


def test_make_symlink_skips_where_the_account_lacks_the_privilege(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    refused = OSError(1, "A required privilege is not held by the client")
    refused.winerror = 1314  # as Windows sets it: ERROR_PRIVILEGE_NOT_HELD
    refuse(refused, monkeypatch)
    with pytest.raises(pytest.skip.Exception, match="cannot make symlinks"):
        make_symlink(tmp_path / "link", tmp_path)


@pytest.mark.parametrize(
    "error",
    [FileExistsError(17, "File exists"), PermissionError(13, "Permission denied")],
)
def test_make_symlink_fails_the_test_on_any_other_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: OSError
) -> None:
    # Skipping on every OSError hid a link that could not be made as a skip,
    # on any platform (#235).
    refuse(error, monkeypatch)
    with pytest.raises(type(error)):
        make_symlink(tmp_path / "link", tmp_path)
