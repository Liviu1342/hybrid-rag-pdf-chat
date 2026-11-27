"""Tests for turning HTML into paragraphs."""

from html_text import SKIPPED_TAGS, html_to_paragraphs


def test_visible_text_is_kept_and_headings_are_marked() -> None:
    html = "<head><title>Ignored</title></head><h1>Refunds</h1><p>Within <b>30</b>\n days.</p>"
    assert html_to_paragraphs(html) == [("Refunds", True), ("Within 30 days.", False)]


def test_extra_tags_can_be_skipped() -> None:
    html = "<nav><a>Home</a> <a>Contact</a></nav><p>The article.</p>"
    assert html_to_paragraphs(html, SKIPPED_TAGS | {"nav"}) == [("The article.", False)]


def test_elements_can_be_hidden_by_class() -> None:
    html = (
        '<h2>Cast<span class="mw-editsection">[ edit ]</span></h2>'
        '<p>Tobey Maguire as Nick.<sup class="reference">[9]</sup></p>'
        '<p><a class="reference">A link that stays</a></p>'
        '<div class="navbox"><div>Other films</div><div>More films</div></div>'
        '<p>After the box.</p>'
    )
    hidden = frozenset({"mw-editsection", "sup.reference", "navbox"})
    assert html_to_paragraphs(html, skipped_classes=hidden) == [
        ("Cast", True),
        ("Tobey Maguire as Nick.", False),
        ("A link that stays", False),  # "sup.reference" hides only sup tags
        ("After the box.", False),  # the nested divs did not end the hiding too early
    ]


def test_a_void_tag_with_a_hidden_class_hides_nothing_else() -> None:
    html = '<p>Before</p><hr class="navbox"><p>After</p>'
    assert html_to_paragraphs(html, skipped_classes=frozenset({"navbox"})) == [
        ("Before", False),
        ("After", False),
    ]