"""The speech language a text is spoken in, from the script it is written in."""

import pytest

from pipecat_oogam.scripts import dominant_script, is_refusal, language_for_refusal, language_for_text

TAMIL = "உங்கள் கணக்கில் இருப்பு உள்ளது."


@pytest.mark.parametrize(
    "text,configured,spoken",
    [
        ("नमस्ते, आपका खाता चालू है।", "HIN", "HIN"),
        ("Your balance is 25,000 rupees.", "HIN", "HIN"),  # Latin is spoken in any language
        ("आपका loan approve हो गया है।", "HIN", "HIN"),
        (TAMIL, "HIN", "TAM"),
        ("નમસ્તે, તમારું ખાતું ચાલુ છે.", "HIN", "GUJ"),
        ("آپ کا بیلنس پچیس ہزار روپے ہے۔", "HIN", "URD"),
        ("Your balance is ready, நன்றி.", "HIN", "TAM"),  # the engine ignores the Latin part
        ("नमस्ते, आपका بیلنس पच्चीस हज़ार रुपये है।", "HIN", "HIN"),  # mostly Devanagari
        ("आपका بیلنس 25,000 رupe ہے", "HIN", "URD"),  # mostly Arabic script: what Sutra once wrote
        ("नमस्ते, आपका खाता चालू है।", "ENG", "HIN"),
        ("नमस्ते, आपका खाता चालू है।", "MAR", "MAR"),  # same script: the configured language stays
        ("নমস্কার, আপনার অ্যাকাউন্ট চালু আছে।", "ASS", "ASS"),
        ("السلام علیکم", "SND", "SND"),  # Sindhi is written in both
        ("नमस्ते", "SND", "SND"),
        ("12345 ₹ ... !", "TAM", "TAM"),
        ("", "HIN", "HIN"),
    ],
)
def test_language_follows_the_script(text, configured, spoken):
    assert language_for_text(text, configured) == spoken


def test_dominant_script_ignores_latin():
    assert dominant_script("Hello, your account is active.") is None
    assert dominant_script("Your balance છે પચ્ચીસ હજાર rupees only.") == "gujarati"
    assert dominant_script("ᱡᱚᱦᱟᱨ") == "olchiki"


def test_reading_a_refusal():
    refused = ('upstream_error: NAAD upstream returned 400: {"detail":"text is predominantly Oriya script but '
               'language=HIN expects Devanagari; send the matching language code"}')
    assert language_for_refusal(refused) == "ODI"
    assert language_for_refusal(refused.replace("Oriya", "MeeteiMayek")) == "MNI"
    assert language_for_refusal("insufficient_credits: Wallet is empty") is None
    assert is_refusal(refused)
    assert not is_refusal('upstream_error: NAAD upstream returned 429: {"error":"stream capacity busy"}')
