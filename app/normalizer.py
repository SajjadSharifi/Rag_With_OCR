import re

# Mapping Arabic letter variants to standard Persian characters
_ARABIC_TO_PERSIAN_CHARS = str.maketrans({
    "\u064a": "\u06cc",  # Arabic Yeh -> Persian Yeh
    "\u0649": "\u06cc",  # Alef Maksura -> Persian Yeh
    "\u0643": "\u06a9",  # Arabic Kaf -> Persian Kaf
    "\u06c0": "\u0647",  # Heh with Yeh above -> Heh
    "\u0629": "\u0647",  # Teh Marbuta -> Heh
})

# Mapping Persian and Arabic-Indic digits to ASCII digits for consistent number/code matching
_DIGITS_TO_ASCII = str.maketrans({
    "۰": "0", "۱": "1", "۲": "2", "۳": "3", "۴": "4",
    "۵": "5", "۶": "6", "۷": "7", "۸": "8", "۹": "9",
    "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4",
    "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
})

# Arabic diacritics (Tashkeel) and Tatweel (Kashida)
_DIACRITICS_RE = re.compile(r"[\u064b-\u065f\u0670\u0640]")
# Invisible control characters except ZWNJ (\u200c) and newlines
_CONTROL_CHARS_RE = re.compile(r"[\u200b\u200d\u200e\u200f\ufeff]")
_MULTI_SPACES_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINES_RE = re.compile(r"\n{3,}")
_ZWNJ_SPACES_RE = re.compile(r"\s*\u200c\s*")


def clean_display_text(text: str) -> str:
    """
    Cleans Persian text for LLM context and human readability while preserving
    Markdown formatting, newlines, and valid half-spaces (ZWNJ).
    """
    if not text:
        return ""

    text = text.translate(_ARABIC_TO_PERSIAN_CHARS)
    text = _CONTROL_CHARS_RE.sub("", text)
    text = _ZWNJ_SPACES_RE.sub("\u200c", text)
    # Normalize spaces per line so Markdown tables and line breaks remain intact
    lines = [_MULTI_SPACES_RE.sub(" ", line).strip() for line in text.splitlines()]
    text = "\n".join(lines)
    text = _MULTI_NEWLINES_RE.sub("\n\n", text)
    return text.strip()


def normalize_for_search(text: str) -> str:
    """
    Normalizes Persian text for embedding and sparse lexical search.
    Unifies digits, removes diacritics, and normalizes half-space spacing.
    """
    text = clean_display_text(text)
    if not text:
        return ""

    text = text.translate(_DIGITS_TO_ASCII)
    text = _DIACRITICS_RE.sub("", text)
    # Replace ZWNJ with a regular space only in the search representation
    # so "می‌شود" and "می شود" produce closer lexical matches
    text = text.replace("\u200c", " ")
    text = _MULTI_SPACES_RE.sub(" ", text)
    return text.strip()


def is_garbled_text(text: str) -> bool:
    """
    Heuristic detector for broken Persian PDFs (e.g., missing ToUnicode CMap)
    or scanned pages that produced almost no readable text.
    """
    stripped = text.strip()
    if len(stripped) < 20:
        return True

    # High ratio of replacement characters or private-use unicode symbols
    bad_chars = sum(
        1 for ch in stripped if ch == "\ufffd" or ("\ue000" <= ch <= "\uf8ff")
    )
    if bad_chars / len(stripped) > 0.15:
        return True

    # Check if text contains at least some Persian/Arabic or Latin alphanumeric chars
    valid_chars = len(re.findall(r"[A-Za-z0-9\u0600-\u06FF]", stripped))
    return (valid_chars / len(stripped)) < 0.25