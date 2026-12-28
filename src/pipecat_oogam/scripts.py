"""The speech language a text should be spoken in, from the script it is written in.

Oogam's speech engine checks that a text is written in the script of the
``language`` it is asked to speak, and refuses it otherwise::

    text is predominantly Tamil script but language=HIN expects Devanagari

A voice agent meets this whenever its LLM answers in another language than the
TTS was set to — the caller switched language, or the model slipped a sentence
of another script into its reply — and the caller would hear nothing.

Measured against the live engine (15 Nov 2026):

* The engine ignores Latin letters, digits and punctuation, and judges a text by
  the Indian or Arabic script with the most characters. ``Your balance is ready,
  நன்றி`` counts as Tamil.
* Every language accepts Latin text (English words, Hinglish).
* A language accepts only the scripts it is written in.

So: when the script a text is mostly written in is not one the configured
language uses, speak it in that script's own language.
"""

from __future__ import annotations

import re

# script -> Unicode ranges
_RANGES: dict[str, tuple[tuple[int, int], ...]] = {
    "devanagari": ((0x0900, 0x097F), (0xA8E0, 0xA8FF)),
    "bengali": ((0x0980, 0x09FF),),
    "gurmukhi": ((0x0A00, 0x0A7F),),
    "gujarati": ((0x0A80, 0x0AFF),),
    "odia": ((0x0B00, 0x0B7F),),
    "tamil": ((0x0B80, 0x0BFF),),
    "telugu": ((0x0C00, 0x0C7F),),
    "kannada": ((0x0C80, 0x0CFF),),
    "malayalam": ((0x0D00, 0x0D7F),),
    "arabic": ((0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)),
    "olchiki": ((0x1C50, 0x1C7F),),
    "meetei": ((0xABC0, 0xABFF), (0xAAE0, 0xAAFF)),
}

# The scripts each speech language is written in (Latin is accepted by all).
_WRITTEN_IN: dict[str, tuple[str, ...]] = {
    "HIN": ("devanagari",),
    "MAR": ("devanagari",),
    "NEP": ("devanagari",),
    "KON": ("devanagari",),
    "BHO": ("devanagari",),
    "CHA": ("devanagari",),
    "MAI": ("devanagari",),
    "DOG": ("devanagari",),
    "MWR": ("devanagari",),
    "HAR": ("devanagari",),
    "SAN": ("devanagari",),
    "MAG": ("devanagari",),
    "BRX": ("devanagari",),
    "GUJ": ("gujarati",),
    "GUK": ("gujarati",),
    "PUN": ("gurmukhi",),
    "BEN": ("bengali",),
    "ASS": ("bengali",),
    "MNI": ("bengali", "meetei"),
    "TAM": ("tamil",),
    "TEL": ("telugu",),
    "KAN": ("kannada",),
    "MAL": ("malayalam",),
    "ODI": ("odia",),
    "URD": ("arabic",),
    "KAS": ("arabic",),
    "SND": ("arabic", "devanagari"),
    "SAT": ("olchiki", "devanagari"),
    "ENG": (),
}

# The language a script is spoken in when the configured one does not write it.
_LANGUAGE_OF: dict[str, str] = {
    "devanagari": "HIN",
    "gujarati": "GUJ",
    "gurmukhi": "PUN",
    "bengali": "BEN",
    "tamil": "TAM",
    "telugu": "TEL",
    "kannada": "KAN",
    "malayalam": "MAL",
    "odia": "ODI",
    "arabic": "URD",
    "olchiki": "SAT",
    "meetei": "MNI",
}

# The engine's own names for scripts, as they appear in its refusals.
_ENGINE_NAMES: dict[str, str] = {
    "devanagari": "devanagari",
    "gujarati": "gujarati",
    "gurmukhi": "gurmukhi",
    "bengali": "bengali",
    "tamil": "tamil",
    "telugu": "telugu",
    "kannada": "kannada",
    "malayalam": "malayalam",
    "oriya": "odia",
    "odia": "odia",
    "arabic": "arabic",
    "olchiki": "olchiki",
    "meeteimayek": "meetei",
}
_REFUSAL = re.compile(r"text is predominantly ([A-Za-z/ ]+?) script but language=", re.IGNORECASE)
_UPSTREAM_STATUS = re.compile(r"upstream returned (\d{3})")


def dominant_script(text: str) -> str | None:
    """The Indian or Arabic script most of ``text`` is written in, or None.

    Latin letters, digits and punctuation do not count — the engine ignores
    them too — so English text, or Hinglish in Latin letters, gives None.
    """
    counts: dict[str, int] = {}
    for ch in text:
        cp = ord(ch)
        if cp < 0x0600:
            continue
        for script, ranges in _RANGES.items():
            if any(lo <= cp <= hi for lo, hi in ranges):
                counts[script] = counts.get(script, 0) + 1
                break
    if not counts:
        return None
    return max(counts, key=lambda s: counts[s])


def language_for_text(text: str, configured: str) -> str:
    """The speech code to send for ``text``: ``configured`` when the text fits
    it, else the language its script belongs to."""
    script = dominant_script(text)
    if script is None or script in _WRITTEN_IN.get(configured, ()):
        return configured
    return _LANGUAGE_OF.get(script, configured)


def language_for_refusal(detail: str) -> str | None:
    """The speech code for the script the engine says a refused text is in."""
    m = _REFUSAL.search(detail or "")
    if not m:
        return None
    name = m.group(1).split("/")[0].replace(" ", "").lower()
    script = _ENGINE_NAMES.get(name)
    return _LANGUAGE_OF.get(script) if script else None


def is_refusal(detail: str) -> bool:
    """Whether an error body says the engine refused the request itself (an
    upstream 4xx other than "busy") — something a retry cannot fix."""
    m = _UPSTREAM_STATUS.search(detail or "")
    if not m:
        return False
    status = int(m.group(1))
    return 400 <= status < 500 and status not in (408, 429)
