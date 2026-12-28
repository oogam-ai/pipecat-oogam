"""Language codes for Oogam.

Oogam uses two code systems, and the same language has a code in each:

* the realtime socket (streaming STT) takes short codes — ``hi``, ``gu``,
  ``en-IN`` — the same ones as Live talk;
* the REST speech endpoints (TTS) take 3-letter codes — ``HIN``, ``GUJ``,
  ``ENG``.

Indian English is ``en-IN`` on the socket and ``ENG`` for speech. Plain
``en`` on the socket is American English.

The table follows https://oogam.ai/docs/models#languages. Languages that
Pipecat's ``Language`` enum does not have (Bhojpuri, Chhattisgarhi, Marwadi,
Haryanvi, Magahi, Gujarati Kathiyawadi) can be passed as their short code
string.
"""

from __future__ import annotations

from pipecat.transcriptions.language import Language

# realtime short code -> TTS 3-letter code
_LANGUAGES: dict[str, str] = {
    "hi": "HIN",
    "en-IN": "ENG",
    "en": "ENG",
    "gu": "GUJ",
    "pa": "PUN",
    "ne": "NEP",
    "mr": "MAR",
    "ta": "TAM",
    "te": "TEL",
    "kn": "KAN",
    "ml": "MAL",
    "bn": "BEN",
    "ur": "URD",
    "or": "ODI",
    "sd": "SND",
    "kok": "KON",
    "as": "ASS",
    "bho": "BHO",
    "cha": "CHA",
    "mai": "MAI",
    "doi": "DOG",
    "mwr": "MWR",
    "bgc": "HAR",
    "sa": "SAN",
    "ks": "KAS",
    "mag": "MAG",
    "mni": "MNI",
    "sat": "SAT",
    "brx": "BRX",
    "guk": "GUK",
}
_BY_LOWER = {code.lower(): code for code in _LANGUAGES}
_FROM_TTS = {}
for _short, _tts in _LANGUAGES.items():
    # ENG maps back to Indian English, the variant Oogam is built for.
    _FROM_TTS.setdefault(_tts, "en-IN" if _tts == "ENG" else _short)

SUPPORTED_REALTIME_CODES = tuple(_LANGUAGES)


def _raw(language: Language | str) -> str:
    value = language.value if isinstance(language, Language) else str(language)
    return value.strip()


def to_realtime_code(language: Language | str | None) -> str | None:
    """The realtime-socket code for a language, or None if Oogam does not serve it.

    ``Language.HI`` and ``Language.HI_IN`` → ``hi``; ``Language.EN_IN`` →
    ``en-IN``; any other English → ``en``; ``"GUJ"`` → ``gu``.
    """
    if language is None:
        return None
    raw = _raw(language)
    if not raw:
        return None
    if raw.upper() in _FROM_TTS and len(raw) == 3 and raw.isupper():
        return _FROM_TTS[raw.upper()]
    low = raw.lower().replace("_", "-")
    if low in _BY_LOWER:
        return _BY_LOWER[low]
    base = low.split("-")[0]
    if base == "en":
        return "en-IN" if low == "en-in" else "en"
    return _BY_LOWER.get(base)


def to_tts_code(language: Language | str | None) -> str | None:
    """The 3-letter speech code for a language, or None if Oogam does not serve it."""
    short = to_realtime_code(language)
    return _LANGUAGES.get(short) if short else None


def from_realtime_code(code: str | None) -> Language | None:
    """A Pipecat ``Language`` for a realtime code, when the enum has one."""
    if not code:
        return None
    try:
        return Language(code)
    except ValueError:
        pass
    try:
        return Language(code.split("-")[0])
    except ValueError:
        return None
