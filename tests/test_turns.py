"""When OogamSTTService finalizes: held through breaths, at once on Smart Turn's COMPLETE."""

import math
import struct
import time

from pipecat.audio.turn.base_turn_analyzer import EndOfTurnState
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.frames.frames import InputAudioRawFrame, VADUserStartedSpeakingFrame, VADUserStoppedSpeakingFrame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.tests.utils import SleepFrame, run_test

from pipecat_oogam import OogamSmartTurnStopStrategy, OogamSTTService, OogamTurnCompleteFrame


class _Sink:
    async def send(self, data):
        pass


class OfflineSTT(OogamSTTService):
    """The real service with the socket replaced by a list of what it would send."""

    def __init__(self, **kwargs):
        super().__init__(api_key="sk-setu-test", **kwargs)
        self._websocket = _Sink()
        self.sent: list[tuple[float, str]] = []
        self.stops: list[float] = []

    async def _connect(self):
        pass

    async def _disconnect(self):
        await self._cancel_hold()

    def _is_websocket_open(self) -> bool:
        return True

    async def _send_json(self, obj):
        self.sent.append((time.monotonic(), obj["type"]))

    async def process_frame(self, frame, direction):
        if isinstance(frame, VADUserStoppedSpeakingFrame):
            self.stops.append(time.monotonic())
        await super().process_frame(frame, direction)


def started():
    return VADUserStartedSpeakingFrame()


def stopped():
    return VADUserStoppedSpeakingFrame(stop_secs=0.2)


def audio(ms: int, amplitude: int) -> list[InputAudioRawFrame]:
    """20 ms frames of a 220 Hz tone (amplitude 0 = silence) at 16 kHz."""
    frames, n = [], 0
    for _ in range(ms // 20):
        samples = [int(amplitude * math.sin(2 * math.pi * 220 * (n + i) / 16000)) for i in range(320)]
        n += 320
        frames.append(InputAudioRawFrame(audio=struct.pack("<320h", *samples), sample_rate=16000, num_channels=1))
    return frames


async def test_a_pause_is_finalized_after_the_hold():
    stt = OfflineSTT()
    await run_test(stt, frames_to_send=[started(), stopped(), SleepFrame(sleep=0.8)])
    assert [kind for _, kind in stt.sent] == ["finalize"]
    assert 0.3 < stt.sent[0][0] - stt.stops[0] < 0.6


async def test_a_breath_inside_a_sentence_is_not_finalized():
    # Stop, then speech again within the hold: one utterance, one finalize at its real end.
    stt = OfflineSTT()
    frames = [started(), stopped(), SleepFrame(sleep=0.2), started(), SleepFrame(sleep=0.3), stopped(), SleepFrame(sleep=0.8)]
    await run_test(stt, frames_to_send=frames)
    assert [kind for _, kind in stt.sent] == ["finalize"]
    assert stt.sent[0][0] > stt.stops[1]  # after the second stop, not the breath


async def test_the_caller_carrying_on_cancels_the_hold_before_vad_notices():
    # Pipecat's VAD can take ~0.4 s to report a soft restart; the audio shows it at once.
    stt = OfflineSTT()
    frames = [started(), *audio(300, 8000), stopped(), *audio(100, 0), *audio(100, 6000), SleepFrame(sleep=0.7)]
    await run_test(stt, frames_to_send=frames)
    assert stt.sent == []


async def test_quiet_audio_during_the_hold_still_finalizes():
    stt = OfflineSTT()
    frames = [started(), *audio(300, 8000), stopped(), *audio(300, 150), SleepFrame(sleep=0.7)]
    await run_test(stt, frames_to_send=frames)
    assert [kind for _, kind in stt.sent] == ["finalize"]


async def test_smart_turn_complete_finalizes_at_once_and_only_once():
    stt = OfflineSTT()
    frames = [started(), stopped(), OogamTurnCompleteFrame(), SleepFrame(sleep=0.8)]
    down, up = await run_test(stt, frames_to_send=frames)
    assert [kind for _, kind in stt.sent] == ["finalize"]
    assert stt.sent[0][0] - stt.stops[0] < 0.15
    # The frame exists only to reach the STT; it goes no further.
    assert not [f for f in down + up if isinstance(f, OogamTurnCompleteFrame)]


async def test_complete_before_the_vad_stop_still_finalizes_once():
    stt = OfflineSTT()
    frames = [started(), OogamTurnCompleteFrame(), stopped(), SleepFrame(sleep=0.8)]
    await run_test(stt, frames_to_send=frames)
    assert [kind for _, kind in stt.sent] == ["finalize"]


async def test_each_new_utterance_gets_its_own_finalize():
    stt = OfflineSTT()
    frames = [started(), stopped(), SleepFrame(sleep=0.6), started(), stopped(), OogamTurnCompleteFrame(), SleepFrame(sleep=0.3)]
    await run_test(stt, frames_to_send=frames)
    assert [kind for _, kind in stt.sent] == ["finalize", "finalize"]


async def test_hold_zero_finalizes_at_every_vad_stop():
    stt = OfflineSTT(finalize_hold_ms=0)
    await run_test(stt, frames_to_send=[started(), stopped(), SleepFrame(sleep=0.2)])
    assert [kind for _, kind in stt.sent] == ["finalize"]
    assert stt.sent[0][0] - stt.stops[0] < 0.05


async def test_finalize_off_ignores_smart_turn_too():
    stt = OfflineSTT(finalize_on_vad_stop=False)
    await run_test(stt, frames_to_send=[started(), stopped(), OogamTurnCompleteFrame(), SleepFrame(sleep=0.6)])
    assert stt.sent == []


async def test_the_strategy_signals_complete_upstream(monkeypatch):
    verdict = {"state": EndOfTurnState.COMPLETE}

    async def fake_analyze(self):
        return verdict["state"], None

    monkeypatch.setattr(LocalSmartTurnAnalyzerV3, "analyze_end_of_turn", fake_analyze)
    strategy = OogamSmartTurnStopStrategy(max_wait=1.5)
    assert strategy._turn_analyzer.params.stop_secs == 1.5
    pushed = []

    async def on_push(_strategy, frame, direction):
        pushed.append((type(frame), direction))

    strategy.add_event_handler("on_push_frame", on_push)
    assert (await strategy._turn_analyzer.analyze_end_of_turn())[0] == EndOfTurnState.COMPLETE
    verdict["state"] = EndOfTurnState.INCOMPLETE
    await strategy._turn_analyzer.analyze_end_of_turn()
    assert pushed == [(OogamTurnCompleteFrame, FrameDirection.UPSTREAM)]
