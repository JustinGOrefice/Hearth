"""HEARTH_THINKING and HEARTH_SAVE_SESSIONS take a known on or off word (#512)."""

from __future__ import annotations

import pytest

from hearth.config import Settings

ON_WORDS = ("on", "1", "true", "yes", "On", " YES ")
OFF_WORDS = ("off", "0", "false", "no", "OFF ", "No")


@pytest.mark.parametrize(
    ("name", "field"),
    [("HEARTH_THINKING", "thinking"), ("HEARTH_SAVE_SESSIONS", "save_sessions")],
)
def test_on_words_turn_a_setting_on(name: str, field: str) -> None:
    for word in ON_WORDS:
        assert getattr(Settings.from_env({name: word}), field) is True


@pytest.mark.parametrize(
    ("name", "field"),
    [("HEARTH_THINKING", "thinking"), ("HEARTH_SAVE_SESSIONS", "save_sessions")],
)
def test_off_words_turn_a_setting_off(name: str, field: str) -> None:
    for word in OFF_WORDS:
        assert getattr(Settings.from_env({name: word}), field) is False


@pytest.mark.parametrize("name", ["HEARTH_THINKING", "HEARTH_SAVE_SESSIONS"])
def test_any_other_word_stops_with_an_error_that_names_the_setting(name: str) -> None:
    for word in ("disable", "disabled", "n", "none", "of", "maybe"):
        with pytest.raises(ValueError, match=rf"^{name}="):
            Settings.from_env({name: word})


def test_defaults_are_unchanged() -> None:
    settings = Settings.from_env({})
    assert settings.thinking is False
    assert settings.save_sessions is True
