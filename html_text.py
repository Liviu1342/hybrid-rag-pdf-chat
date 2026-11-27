"""Turn HTML into plain-text paragraphs, using only the standard library."""

from html.parser import HTMLParser

BLOCK_TAGS = {"p", "div", "li", "blockquote", "tr", "br", "h1", "h2", "h3", "h4", "h5", "h6"}
HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
SKIPPED_TAGS = {"head", "script", "style"}  # their text is not part of the content
# Tags that never have a closing tag: hiding one of them would hide the rest of the page
VOID_TAGS = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}


class ParagraphParser(HTMLParser):
    """Collect the visible text of an HTML document as (text, is_heading) paragraphs.

    It only reads text: it never loads external files or runs scripts.
    skipped_tags lets a caller hide more parts, e.g. menus on a web page.
    skipped_classes hides elements by their CSS class: "navbox" hides any tag
    with that class, "sup.reference" only a sup tag with it.
    """

    def __init__(
        self, skipped_tags: set[str] = SKIPPED_TAGS, skipped_classes: frozenset[str] = frozenset()
    ) -> None:
        super().__init__()
        self._skipped_tags = skipped_tags
        self._skipped_classes = skipped_classes
        self.paragraphs: list[tuple[str, bool]] = []
        self._words: list[str] = []
        self._in_heading = False
        self._skip_depth = 0  # > 0 while inside a skipped tag
        self._hidden_tag: str | None = None  # the tag hidden by its class, while inside it
        self._hidden_depth = 0  # the same tag can be nested: <div><div></div></div>

    def _end_paragraph(self) -> None:
        text = " ".join(" ".join(self._words).split())  # collapse spaces and new lines
        if text:
            self.paragraphs.append((text, self._in_heading))
        self._words = []

    def _is_hidden_by_class(self, tag: str, attrs: list[tuple[str, str | None]]) -> bool:
        if tag in VOID_TAGS or not self._skipped_classes:
            return False
        classes = (dict(attrs).get("class") or "").split()  # class="a b" -> ["a", "b"]
        return any(
            name in self._skipped_classes or f"{tag}.{name}" in self._skipped_classes
            for name in classes
        )

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._hidden_tag is not None:  # inside a hidden element: only count nesting
            if tag == self._hidden_tag:
                self._hidden_depth += 1
            return
        if self._is_hidden_by_class(tag, attrs):
            self._hidden_tag = tag
            self._hidden_depth = 1
        elif tag in self._skipped_tags:
            self._skip_depth += 1
        elif tag in BLOCK_TAGS:
            self._end_paragraph()  # a new block closes the previous one
            self._in_heading = tag in HEADING_TAGS

    def handle_endtag(self, tag: str) -> None:
        if self._hidden_tag is not None:
            if tag == self._hidden_tag:
                self._hidden_depth -= 1
                if self._hidden_depth == 0:  # the hidden element is closed
                    self._hidden_tag = None
            return
        if tag in self._skipped_tags:
            self._skip_depth = max(0, self._skip_depth - 1)
        elif tag in BLOCK_TAGS:
            self._end_paragraph()
            self._in_heading = False

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and self._hidden_tag is None:
            self._words.append(data)

    def close(self) -> None:
        super().close()
        self._end_paragraph()  # text after the last tag


def html_to_paragraphs(
    html: str, skipped_tags: set[str] = SKIPPED_TAGS, skipped_classes: frozenset[str] = frozenset()
) -> list[tuple[str, bool]]:
    """Return the visible text of an HTML document as (text, is_heading) paragraphs."""
    parser = ParagraphParser(skipped_tags, skipped_classes)
    parser.feed(html)
    parser.close()
    return parser.paragraphs