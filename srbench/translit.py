"""Serbian Cyrillic -> Latin (gajica) transliteration.

Only this direction is lossless and deterministic; Latin -> Cyrillic is ambiguous
(e.g. "nadživeti" is н-а-д-ж, not н-а-џ), so corpora are kept in Cyrillic.
"""

from __future__ import annotations

_LOWER = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "ђ": "đ", "е": "e", "ж": "ž",
    "з": "z", "и": "i", "ј": "j", "к": "k", "л": "l", "љ": "lj", "м": "m", "н": "n",
    "њ": "nj", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "ћ": "ć", "у": "u",
    "ф": "f", "х": "h", "ц": "c", "ч": "č", "џ": "dž", "ш": "š",
}


def cyr_to_lat(text: str) -> str:
    out = []
    for i, ch in enumerate(text):
        low = ch.lower()
        if low not in _LOWER:
            out.append(ch)
            continue
        lat = _LOWER[low]
        if ch != low:  # uppercase source letter
            if len(lat) == 2:
                # Digraphs: "LJUBAV" inside an all-caps word, "Ljubav" otherwise.
                nxt = text[i + 1] if i + 1 < len(text) else ""
                prev = text[i - 1] if i > 0 else ""
                all_caps = (nxt.isalpha() and nxt.isupper()) or (prev.isalpha() and prev.isupper() and not nxt.isalpha())
                lat = lat.upper() if all_caps else lat.capitalize()
            else:
                lat = lat.upper()
        out.append(lat)
    return "".join(out)
