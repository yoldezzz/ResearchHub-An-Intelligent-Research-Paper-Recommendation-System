"""Text cleaning for titles, abstracts and tags."""
import html
import re
import unicodedata

_ACCENTS = {"'": "\u0301", "`": "\u0300", "^": "\u0302", '"': "\u0308",
            "~": "\u0303", "=": "\u0304", ".": "\u0307"}
_ACCENT = re.compile(r"""\\(['`^"~=.])\s*\{?\s*\\?([A-Za-z])\s*\}?""")
# Only known tags are stripped: a generic <...> pattern would eat "p<a and b>c".
_HTML = re.compile(r"</?(?:p|i|b|u|em|strong|sub|sup|br|a|span|div|title|sec|italic|bold|"
                   r"abstract|abstracttext|h[1-6]|ul|ol|li|font|tt|inf)(?:\s+[\w:-]+=[^<>]*)?\s*/?>", re.I)
# UTF-8 bytes that were once decoded as cp1252/Latin-1, e.g. "Ã©" for "é".
_MOJIBAKE = re.compile("[\u00c2-\u00f4][\u0080-\u00bf\u0152\u0153\u0160\u0161\u0178\u017d\u017e"
                       "\u0192\u02c6\u02dc\u2013\u2014\u2018-\u201e\u2020-\u2022\u2026\u2030"
                       "\u2039\u203a\u20ac\u2122]{1,3}")
_ADMIN_TAG = re.compile(r"^(?:.*_import.*|.*import_.*|reimport|no_tag|todo.*|.*to_?read|unread|read|"
                        r"toread.*|important|importantpapers|printed|imported)$")
_STOP = {"the", "of", "and", "to", "in", "a", "is", "for", "that", "we", "with", "this",
         "are", "on", "by", "as", "an", "be", "from", "it", "or", "which"}


def decode_line(raw: bytes) -> str:
    """The raw CSV mixes UTF-8 lines with a few Latin-1 ones."""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def _fix_mojibake(m: re.Match) -> str:
    raw = b""
    for ch in m[0]:
        try:
            raw += ch.encode("cp1252")
        except UnicodeEncodeError:
            raw += ch.encode("latin-1", "ignore")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return m[0]


def clean_text(s: str) -> str:
    s = _MOJIBAKE.sub(_fix_mojibake, s)
    s = html.unescape(html.unescape(s))
    s = _HTML.sub(" ", s)
    s = s.replace("\\{", "{").replace("\\}", "}")
    s = _ACCENT.sub(lambda m: m[2] + _ACCENTS[m[1]], s)
    s = re.sub(r"\\([&%$#_])", r"\1", s)
    s = re.sub(r"\\[A-Za-z]+\s?", " ", s)      # remaining LaTeX commands
    s = re.sub(r"[{}\\]", "", s)
    s = unicodedata.normalize("NFC", s)
    return re.sub(r"\s+", " ", s).strip()


def looks_english(s: str, threshold: float = 0.10) -> bool:
    """English prose is ~25-45% function words; other languages are near zero."""
    words = re.findall(r"[^\W\d_]+", s.lower())
    return bool(words) and sum(w in _STOP for w in words) / len(words) >= threshold


def normalize_tag(t: str) -> str:
    t = re.sub(r"[\s\-_]+", "_", t.lower().strip())
    return t.strip("_.,;:*'\"")


def is_admin_tag(t: str) -> bool:
    """Library-management tags (import batches, reading status) carry no topic."""
    return bool(_ADMIN_TAG.match(t))
