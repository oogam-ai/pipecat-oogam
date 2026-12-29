"""OogamSTTService.

The gateway tests need a local Oogam gateway with a stand-in engine (Oogam's
internal dev stack); OOGAM_DEV_STACK points at the JSON file describing it.

Without OOGAM_DEV_STACK they are skipped; the unit tests always run.
"""

import asyncio
import json
import math
import os
import struct

import pytest
from pipecat.frames.frames import (
    ErrorFrame,
    InputAudioRawFrame,
    STTUpdateSettingsFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transcriptions.language import Language

from pipecat_oogam import OogamSTTService

STACK = os.environ.get("OOGAM_DEV_STACK")
needs_stack = pytest.mark.skipif(not STACK, reason="OOGAM_DEV_STACK not set")


def _stack():
    with open(STACK) as f:
        return json.load(f)


def _speech(ms: int, rate: int = 16000) -> list[InputAudioRawFrame]:
    frames, n = [], 0
    for _ in range(ms // 20):
        samples = []
        for _ in range(rate // 50):
            samples.append(int(8000 * math.sin(2 * math.pi * 440 * n / rate)))
            n += 1
        frames.append(InputAudioRawFrame(audio=struct.pack(f"<{len(samples)}h", *samples), sample_rate=rate, num_channels=1))
    return frames


# ── unit ─────────────────────────────────────────────────────────────────


def test_connect_url_carries_the_session_options():
    stt = OogamSTTService(
        api_key="sk-setu-test",
        base_url="wss://example.test/v1/realtime",
        settings=OogamSTTService.Settings(
            language=Language.HI,
            vad_end_silence_ms=1500,
            auto_switch=True,
            candidates=[Language.HI, Language.EN_IN, "gu"],
            min_confidence=0.7,
        ),
    )
    url = stt._build_url()
    assert url.startswith("wss://example.test/v1/realtime?intent=transcription&language=hi")
    assert "vad_end_silence_ms=1500" in url
    assert "auto_switch=true" in url
    assert "candidates=hi%2Cen-IN%2Cgu" in url
    assert "min_confidence=0.7" in url


def test_defaults_to_hindi_and_16khz():
    stt = OogamSTTService(api_key="sk-setu-test")
    assert stt._build_url().endswith("?intent=transcription&language=hi")
    assert stt.send_sample_rate == 16000


def test_unserved_language_fails_at_construction():
    with pytest.raises(ValueError):
        OogamSTTService(api_key="sk-setu-test", settings=OogamSTTService.Settings(language=Language.FR))


def test_api_key_required():
    with pytest.raises(ValueError):
        OogamSTTService(api_key="")


async def test_a_recut_pushes_only_the_new_words():
    stt = OogamSTTService(api_key="sk-setu-test")
    pushed = []

    async def capture(frame, direction=None):
        pushed.append(frame)

    async def nothing(*a, **k):
        return None

    stt.push_frame = capture
    stt.emit_stt_usage_metrics = nothing
    stt._handle_transcription = nothing
    await stt._handle_transcript({"type": "transcript", "text": "मुझे बैलेंस", "language": "hi", "replace": False})
    await stt._handle_transcript({"type": "transcript", "text": "मुझे बैलेंस जानना है", "language": "hi", "replace": True})
    await stt._handle_transcript({"type": "transcript", "text": "दूसरी बात", "language": "hi", "replace": False})
    assert [f.text for f in pushed] == ["मुझे बैलेंस", "जानना है", "दूसरी बात"]
    assert all(isinstance(f, TranscriptionFrame) and f.language == Language.HI for f in pushed)


async def test_a_recut_with_nothing_new_pushes_nothing():
    stt = OogamSTTService(api_key="sk-setu-test")
    pushed = []

    async def capture(frame, direction=None):
        pushed.append(frame)

    async def nothing(*a, **k):
        return None

    stt.push_frame = capture
    stt.emit_stt_usage_metrics = nothing
    stt._handle_transcription = nothing
    stt.stop_ttfb_metrics = nothing
    await stt._handle_transcript({"type": "transcript", "text": "hello there", "replace": False})
    await stt._handle_transcript({"type": "transcript", "text": "Hello there", "replace": True})
    assert [f.text for f in pushed] == ["hello there"]


# ── against the real gateway ──────────────────────────────────────────────


async def test_an_automatic_switch_is_kept_for_a_reconnect_and_can_be_undone():
    stt = OogamSTTService(
        api_key="sk-setu-test",
        settings=OogamSTTService.Settings(language=Language.TA, auto_switch=True),
    )
    sent = []

    async def send(obj):
        sent.append(obj)

    stt._send_json = send
    stt._is_websocket_open = lambda: True

    await stt._handle_message({"type": "language_changed", "from": "ta", "to": "en-IN", "reason": "auto"})
    assert "language=en-IN" in stt._build_url()

    await stt._update_settings(OogamSTTService.Settings(language=Language.TA))
    assert sent == [{"type": "set_lang", "value": "ta"}]

    # The answer to our own request must not overwrite a newer one.
    await stt._handle_message({"type": "language_changed", "from": "en-IN", "to": "hi", "reason": "client"})
    assert "language=ta" in stt._build_url()


@needs_stack
async def test_vad_stop_finalizes_and_a_final_transcript_arrives():
    s = _stack()
    stt = OogamSTTService(api_key=s["api_key"], base_url=s["url"])
    frames = [
        SleepFrame(sleep=0.6),  # session.ready
        VADUserStartedSpeakingFrame(),
        *_speech(1000),
        VADUserStoppedSpeakingFrame(stop_secs=0.2),
        SleepFrame(sleep=0.8),
    ]
    down, up = await run_test(stt, frames_to_send=frames)
    finals = [f for f in down if isinstance(f, TranscriptionFrame)]
    assert len(finals) == 1, [type(f).__name__ for f in down]
    assert finals[0].text.startswith("heard ")
    assert finals[0].language == Language.HI
    # The service's finalize was confirmed by Oogam (from_finalize) …
    assert finals[0].finalized is True
    assert finals[0].result["from_finalize"] is True
    assert not [f for f in up if isinstance(f, ErrorFrame)]


@needs_stack
async def test_input_at_another_rate_is_resampled():
    s = _stack()
    stt = OogamSTTService(api_key=s["api_key"], base_url=s["url"])
    frames = [SleepFrame(sleep=0.6), *_speech(800, rate=8000), VADUserStoppedSpeakingFrame(), SleepFrame(sleep=0.8)]
    down, _ = await run_test(stt, frames_to_send=frames, pipeline_params=None)
    assert [f for f in down if isinstance(f, TranscriptionFrame)]


@needs_stack
async def test_language_change_is_applied_live_without_reconnecting():
    s = _stack()
    stt = OogamSTTService(api_key=s["api_key"], base_url=s["url"])
    changes, connects = [], []

    @stt.event_handler("on_language_changed")
    async def _changed(service, from_code, to_code, reason):
        changes.append((from_code, to_code, reason))

    @stt.event_handler("on_connected")
    async def _connected(service):
        connects.append(1)

    frames = [
        SleepFrame(sleep=0.6),
        STTUpdateSettingsFrame(delta=OogamSTTService.Settings(language=Language.TA)),
        SleepFrame(sleep=0.4),
        *_speech(600),
        VADUserStoppedSpeakingFrame(),
        SleepFrame(sleep=0.8),
    ]
    down, _ = await run_test(stt, frames_to_send=frames)
    assert changes == [("hi", "ta", "client")]
    assert len(connects) == 1
    finals = [f for f in down if isinstance(f, TranscriptionFrame)]
    assert finals and finals[-1].language == Language.TA


@needs_stack
async def test_a_bad_key_is_a_permanent_error():
    s = _stack()
    stt = OogamSTTService(api_key="sk-setu-not-a-real-key", base_url=s["url"])
    _, up = await run_test(stt, frames_to_send=[SleepFrame(sleep=0.3)])
    errors = [f for f in up if isinstance(f, ErrorFrame)]
    assert errors and "401" in errors[0].error and "invalid_api_key" in errors[0].error
