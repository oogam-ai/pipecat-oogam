"""OogamTTSService against a local stand-in for POST /v1/audio/speech."""

import asyncio
import json
import struct
import time

import aiohttp
import pytest
from aiohttp import web
from pipecat.frames.frames import (
    ErrorFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStoppedFrame,
    TTSUpdateSettingsFrame,
)
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transcriptions.language import Language
from pipecat.utils.errors import ErrorCategory

from pipecat_oogam import OogamTTSService


def _pcm(ms: int, rate: int = 24000) -> bytes:
    return struct.pack(f"<{rate * ms // 1000}h", *([1000] * (rate * ms // 1000)))


def _wav_header(rate: int) -> bytes:
    # Streaming WAV: size fields 0xFFFFFFFF, as Oogam sends them.
    return (
        b"RIFF" + struct.pack("<I", 0xFFFFFFFF) + b"WAVEfmt "
        + struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16)
        + b"data" + struct.pack("<I", 0xFFFFFFFF)
    )


# What the live engine expects per language, and what it calls each script.
_EXPECTS = {"HIN": "Devanagari", "GUJ": "Gujarati", "TAM": "Tamil", "URD": "Arabic"}
_BLOCKS = {"Devanagari": (0x0900, 0x097F), "Gujarati": (0x0A80, 0x0AFF), "Tamil": (0x0B80, 0x0BFF), "Arabic": (0x0600, 0x06FF)}
TAMIL = "உங்கள் கணக்கில் இருப்பு உள்ளது."


def _engine_script(text: str):
    """The script the engine would call ``text`` (Latin does not count)."""
    counts = {name: sum(lo <= ord(c) <= hi for c in text) for name, (lo, hi) in _BLOCKS.items()}
    best = max(counts, key=lambda n: counts[n])
    return best if counts[best] else None


@pytest.fixture
async def speech_server():
    seen = []

    async def speech(request):
        body = await request.json()
        seen.append({"body": body, "auth": request.headers.get("Authorization")})
        if body["input"] == "fail":
            return web.json_response({"error": {"code": "invalid_language"}}, status=400)
        if body["input"].startswith("full"):
            # Every place for speech of the workspace is taken.
            return web.json_response(
                {"error": {"message": "10 speech requests of this workspace are running already.",
                           "type": "rate_limit_error", "code": "too_many_sessions"}},
                status=429, headers={"Retry-After": "5"})
        if body["input"].startswith("poor"):
            return web.json_response(
                {"error": {"message": "This request costs about ₹0.30 and ₹0.10 is left in the project's wallet.",
                           "type": "billing_error", "code": "insufficient_credits"}}, status=402)
        if body["input"].startswith("late"):
            # Up to 8 s for a place, then the engine's own first byte.
            await asyncio.sleep(8.5)
        # Oogam refuses text that is not written in the language's script.
        script, expects = _engine_script(body["input"]), _EXPECTS.get(body.get("language"))
        if script and expects and script != expects:
            detail = json.dumps({"detail": f"text is predominantly {script} script but language={body['language']} "
                                           f"expects {expects}; send the matching language code"})
            return web.json_response(
                {"error": {"message": f"NAAD upstream returned 400: {detail}", "type": "invalid_request_error",
                           "code": "upstream_error"}}, status=502)
        resp = web.StreamResponse(headers={"Content-Type": "audio/wav" if body["input"] == "wav" else "audio/pcm"})
        await resp.prepare(request)
        if body["input"] == "wav":
            head = _wav_header(16000)
            # Header split across tiny writes — the case Pipecat's own strip misses.
            for i in range(0, 44, 10):
                await resp.write(head[i : i + 10])
            await resp.write(_pcm(300, 16000))
        else:
            for _ in range(5):
                await resp.write(_pcm(100))
        await resp.write_eof()
        return resp

    app = web.Application()
    app.router.add_post("/v1/audio/speech", speech)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    yield f"http://127.0.0.1:{port}/v1", seen
    await runner.cleanup()


async def _speak(base, text, *, auto_language=True, **settings):
    async with aiohttp.ClientSession() as session:
        tts = OogamTTSService(
            api_key="sk-setu-test",
            aiohttp_session=session,
            base_url=base,
            auto_language=auto_language,
            settings=OogamTTSService.Settings(**settings) if settings else None,
        )
        return await run_test(tts, frames_to_send=[TTSSpeakFrame(text), SleepFrame(sleep=0.5)])


async def test_streams_pcm_and_sends_the_right_request(speech_server):
    base, seen = speech_server
    down, up = await _speak(base, "કેમ છો?", voice="arjun", language=Language.GU)
    audio = [f for f in down if isinstance(f, TTSAudioRawFrame)]
    assert audio, [type(f).__name__ for f in down]
    assert sum(len(f.audio) for f in audio) > 0
    body = seen[0]["body"]
    assert body == {
        "model": "naad-tts-v2",
        "input": "કેમ છો?",
        "voice": "arjun",
        "stream": True,
        "response_format": "pcm",
        "language": "GUJ",
    }
    assert seen[0]["auth"] == "Bearer sk-setu-test"
    assert not [f for f in up if isinstance(f, ErrorFrame)]


async def test_defaults_are_hindi_aditi(speech_server):
    base, seen = speech_server
    await _speak(base, "hello")
    assert seen[0]["body"]["language"] == "HIN"
    assert seen[0]["body"]["voice"] == "aditi"


async def test_wav_fallback_with_a_header_split_across_chunks(speech_server):
    base, _ = speech_server
    down, _ = await _speak(base, "wav")
    audio = b"".join(f.audio for f in down if isinstance(f, TTSAudioRawFrame))
    # No header bytes leaked into the audio: every sample is the 1000 we wrote,
    # possibly resampled — so no 'RIFF' / 'data' marker survives.
    assert audio and b"RIFF" not in audio and b"data" not in audio


async def test_an_api_error_becomes_an_error_frame(speech_server):
    base, _ = speech_server
    down, up = await _speak(base, "fail")
    errors = [f for f in down + up if isinstance(f, ErrorFrame)]
    assert errors and "400" in errors[0].error


# --- text that is not in the TTS language's script ---------------------------------


async def test_another_script_is_spoken_in_its_own_language(speech_server):
    """A Tamil reply while the TTS is set to Hindi is spoken — as Tamil, same voice."""
    base, seen = speech_server
    down, up = await _speak(base, TAMIL, voice="arjun", language=Language.HI)
    assert [f for f in down if isinstance(f, TTSAudioRawFrame)]
    assert not [f for f in down + up if isinstance(f, ErrorFrame)]
    assert [(r["body"]["language"], r["body"]["voice"]) for r in seen] == [("TAM", "arjun")]


async def test_latin_text_stays_in_the_configured_language(speech_server):
    base, seen = speech_server
    await _speak(base, "Your balance is 25,000 rupees.", language=Language.HI)
    assert seen[0]["body"]["language"] == "HIN"


async def test_the_script_is_taken_from_the_refusal(speech_server, monkeypatch):
    """If the service's own reading of the text misses, Oogam's refusal names the
    script and the sentence is sent once more in that script's language."""
    from pipecat_oogam import tts as tts_module

    monkeypatch.setattr(tts_module, "language_for_text", lambda text, configured: configured)
    base, seen = speech_server
    down, up = await _speak(base, TAMIL, language=Language.HI)
    assert [f for f in down if isinstance(f, TTSAudioRawFrame)]
    assert [r["body"]["language"] for r in seen] == ["HIN", "TAM"]
    assert not [f for f in down + up if isinstance(f, ErrorFrame)]


async def test_auto_language_off_reports_the_refusal(speech_server):
    base, seen = speech_server
    down, up = await _speak(base, TAMIL, auto_language=False, language=Language.HI)
    errors = [f for f in down + up if isinstance(f, ErrorFrame)]
    assert errors and "predominantly Tamil script" in errors[0].error and "502" in errors[0].error
    assert [r["body"]["language"] for r in seen] == ["HIN"]
    assert not [f for f in down if isinstance(f, TTSAudioRawFrame)]


@pytest.mark.parametrize("code,sent", [("en-IN", "ENG"), ("ta", "TAM"), ("bho", "BHO"), ("gu", "GUJ")])
async def test_the_language_can_be_updated_with_a_short_code(speech_server, code, sent):
    """What the example's on_language_changed handler does with the code the STT reports."""
    base, seen = speech_server
    async with aiohttp.ClientSession() as session:
        tts = OogamTTSService(api_key="sk-setu-test", aiohttp_session=session, base_url=base)
        await run_test(
            tts,
            frames_to_send=[
                TTSUpdateSettingsFrame(delta=OogamTTSService.Settings(language=code)),
                TTSSpeakFrame("Thank you."),
                SleepFrame(sleep=0.5),
            ],
        )
    assert seen[-1]["body"]["language"] == sent


# --- when every place is taken, or the wallet is short -----------------------------


def _reply(*sentences):
    """What an LLM service sends for one reply."""
    return [LLMFullResponseStartFrame(), *[LLMTextFrame(f"{s}. ") for s in sentences], LLMFullResponseEndFrame()]


async def _converse(base, frames, **kwargs):
    """Run the frames; the time runs until Pipecat has ended the last reply."""
    async with aiohttp.ClientSession() as session:
        tts = OogamTTSService(api_key="sk-setu-test", aiohttp_session=session, base_url=base, **kwargs)
        began = time.monotonic()
        down, up = await run_test(tts, frames_to_send=frames)
        return tts, down, [f for f in down + up if isinstance(f, ErrorFrame)], time.monotonic() - began


async def test_a_sentence_that_waited_for_its_place_is_one_whole_reply(speech_server):
    """First byte after 8.5 s: no false "no audio" error, and the reply ends after its audio."""
    base, _ = speech_server
    _, down, errors, _ = await _converse(base, [TTSSpeakFrame("late")])
    assert not errors, errors[0].error
    kinds = [type(f) for f in down]
    assert kinds.count(TTSStoppedFrame) == 1
    assert kinds.index(TTSStoppedFrame) > max(i for i, k in enumerate(kinds) if k is TTSAudioRawFrame)


@pytest.mark.parametrize("frames", [[TTSSpeakFrame("hello")], _reply("one", "two")], ids=["speak", "reply"])
async def test_a_normal_reply_does_not_wait_for_the_timeout(speech_server, frames):
    base, _ = speech_server
    _, down, errors, seconds = await _converse(base, frames, stop_frame_timeout_s=30)
    assert not errors and [f for f in down if isinstance(f, TTSStoppedFrame)]
    assert seconds < 3


@pytest.mark.parametrize(
    "text,category", [("full", ErrorCategory.RATE_LIMIT), ("poor", ErrorCategory.QUOTA)]
)
async def test_a_refused_sentence_says_why_and_does_not_hold_up_the_next_reply(speech_server, text, category):
    base, _ = speech_server
    frames = _reply("one", text) + _reply(text) + _reply("two")
    tts, down, errors, seconds = await _converse(base, frames, stop_frame_timeout_s=30)
    assert [f.category for f in errors if "Oogam TTS error" in f.error] == [category] * 2
    assert len([f for f in down if isinstance(f, TTSAudioRawFrame)]) > 0
    assert len([f for f in down if isinstance(f, TTSStoppedFrame)]) == 3
    assert tts.is_usable
    assert seconds < 3


async def test_the_agent_speaks_again_after_many_refused_replies(speech_server):
    """Pipecat drops a service after three silent replies in a row; "too many at once" passes."""
    base, seen = speech_server
    frames = [f for i in range(5) for f in [*_reply(f"full {i}"), SleepFrame(sleep=0.1)]] + _reply("hello")
    tts, down, _, _ = await _converse(base, frames)
    assert tts.is_usable
    assert len(seen) == 6
    assert [f for f in down if isinstance(f, TTSAudioRawFrame)]


def test_also_importable_under_the_name_for_http_services():
    from pipecat_oogam import OogamHttpTTSService

    assert OogamHttpTTSService is OogamTTSService
