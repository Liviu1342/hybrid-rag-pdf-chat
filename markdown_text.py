"""Show document text literally in Streamlit, which reads Markdown everywhere."""

import re

# Characters that Markdown (and Streamlit's $...$ math) gives a special meaning
MARKDOWN_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|<>~$])")


def escape_markdown(text: str) -> str:
    """Put a backslash before every special character: "[*] 5$" -> "\\[\\*\\] 5\\$"."""
    return MARKDOWN_SPECIAL.sub(r"\\\1", text)