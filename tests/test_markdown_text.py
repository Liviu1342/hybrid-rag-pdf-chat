"""Tests for showing document text literally."""

from markdown_text import escape_markdown


def test_special_characters_get_a_backslash() -> None:
    assert escape_markdown("Award [*] for *Best* Film, $5") == r"Award \[\*\] for \*Best\* Film, \$5"


def test_plain_text_is_unchanged() -> None:
    assert escape_markdown("Tobey Maguire în rolul lui Nick Carraway") == (
        "Tobey Maguire în rolul lui Nick Carraway"
    )