from pipecat.transcriptions.language import Language

from pipecat_oogam.languages import (
    SUPPORTED_REALTIME_CODES,
    from_realtime_code,
    to_realtime_code,
    to_tts_code,
)


def test_pipecat_languages_map_to_realtime_codes():
    assert to_realtime_code(Language.HI) == "hi"
    assert to_realtime_code(Language.HI_IN) == "hi"
    assert to_realtime_code(Language.GU) == "gu"
    assert to_realtime_code(Language.TA) == "ta"
    assert to_realtime_code(Language.OR) == "or"


def test_english_variants():
    # Indian English is the en-IN socket code; any other English is American.
    assert to_realtime_code(Language.EN_IN) == "en-IN"
    assert to_realtime_code("en-in") == "en-IN"
    assert to_realtime_code(Language.EN) == "en"
    assert to_realtime_code("en-US") == "en"
    assert to_tts_code(Language.EN_IN) == "ENG"


def test_speech_codes():
    assert to_tts_code(Language.HI) == "HIN"
    assert to_tts_code(Language.OR) == "ODI"
    assert to_tts_code("bgc") == "HAR"  # Haryanvi
    assert to_tts_code(Language.DOI) == "DOG"


def test_codes_pipecat_has_no_enum_for_pass_through():
    for code in ("bho", "cha", "mwr", "mag", "guk"):
        assert to_realtime_code(code) == code


def test_three_letter_codes_are_accepted_as_input():
    assert to_realtime_code("GUJ") == "gu"
    assert to_realtime_code("ENG") == "en-IN"


def test_unserved_languages_are_none():
    assert to_realtime_code(Language.FR) is None
    assert to_tts_code("xx") is None
    assert to_realtime_code("") is None
    assert to_realtime_code(None) is None


def test_every_realtime_code_has_a_speech_code():
    assert len(SUPPORTED_REALTIME_CODES) == 30
    for code in SUPPORTED_REALTIME_CODES:
        assert to_tts_code(code), code


def test_back_to_pipecat():
    assert from_realtime_code("hi") == Language.HI
    assert from_realtime_code("en-IN") == Language.EN_IN
    assert from_realtime_code("bho") is None
    assert from_realtime_code(None) is None
