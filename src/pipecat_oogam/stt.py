"""Oogam streaming speech-to-text for Pipecat.

Streams 16 kHz PCM to ``wss://platform.oogam.ai/v1/realtime?intent=transcription``
and turns Oogam's transcripts into Pipecat ``TranscriptionFrame``s.

Turn-taking stays with the pipeline. When Pipecat's VAD reports that the user
stopped speaking, the service sends Oogam ``{"type": "finalize"}`` and Oogam
closes the turn straight away instead of waiting out its own end-of-turn
silence (~0.8 s). Smart Turn, or any other turn strategy, then decides when the
user's turn is really over, exactly as with any other streaming STT.

A VAD stop also comes at a breath inside a sentence, and Oogam transcribes each
finalized stretch on its own — so the finalize is held for ``finalize_hold_ms``
and dropped if the caller carries on. With :class:`OogamSmartTurnStopStrategy`,
a pause Smart Turn judges to be the end of the turn is finalized at once.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlencode

import numpy as np
from loguru import logger
from websockets.exceptions import InvalidStatus
from websockets.protocol import State

from pipecat.frames.frames import (
    Frame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import WebsocketSTTService
from pipecat.transcriptions.language import Language
from pipecat.utils.errors import ErrorCategory
from pipecat.utils.time import time_now_iso8601
from pipecat.utils.tracing.service_decorators import traced_stt
from pipecat.utils.types import NOT_GIVEN, NotGiven, is_given

from pipecat_oogam.languages import from_realtime_code, to_realtime_code
from pipecat_oogam.turns import OogamTurnCompleteFrame

DEFAULT_REALTIME_URL = "wss://platform.oogam.ai/v1/realtime"
#: Oogam takes 16 kHz mono PCM16; Pipecat resamples to it.
OOGAM_STT_SAMPLE_RATE = 16000
#: Speech end to final transcript with finalize, until measured on the live engine.
OOGAM_TTFS_P99 = 1.5
#: How long a finalize waits after a VAD stop for the caller to carry on. Pipecat's
#: VAD stops at 0.2 s; Oogam closes a turn by itself at ~0.8 s of silence, so the
#: finalize must go before 0.2 + hold reaches that (hold ≤ ~0.5 s).
DEFAULT_FINALIZE_HOLD_MS = 400
# Pipecat's VAD needs ~0.2 s of speech to report that the caller started again —
# measured at up to ~0.4 s for a soft restart, longer than the hold. So during a
# hold the service also watches the audio itself: this share of the caller's
# speaking level, sustained for _RESUME_MIN_SECS, means they carried on.
_RESUME_LEVEL = 0.3
_RESUME_MIN_RMS = 200.0  # PCM16; ignores line noise when the speaking level is unknown
_RESUME_MIN_SECS = 0.04

# HTTP statuses on the upgrade that retrying cannot fix.
_PERMANENT_STATUS = {
    400: ErrorCategory.INVALID_REQUEST,
    401: ErrorCategory.AUTHENTICATION,
    402: ErrorCategory.QUOTA,
    403: ErrorCategory.AUTHORIZATION,
    404: ErrorCategory.INVALID_REQUEST,
}


@dataclass
class OogamSTTSettings(STTSettings):
    """Settings for :class:`OogamSTTService`.

    Parameters:
        language: The spoken language. Oogam never auto-detects, so this is
            the language a session starts in. Accepts a Pipecat ``Language``
            or an Oogam short code (``"hi"``, ``"en-IN"``, ``"bho"``).
        vad_end_silence_ms: Oogam's own end-of-turn silence, 700–5000 ms.
            Leave unset — ``finalize`` already ends turns as soon as Pipecat's
            VAD does. Reserved: the current engine accepts it but does not act
            on it (it closes a turn after ~0.7–0.8 s of silence regardless).
        auto_switch: Follow a caller who changes language mid-call.
        candidates: With ``auto_switch``, the languages a call may switch to
            (short codes or ``Language``). Empty = any language Oogam detects.
        min_confidence: With ``auto_switch``, the confidence (0–1) a language
            hint needs before the session switches.
    """

    vad_end_silence_ms: int | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    auto_switch: bool | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    candidates: list[str] | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    min_confidence: float | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)


class OogamSTTService(WebsocketSTTService):
    """Oogam realtime speech-to-text.

    Example::

        stt = OogamSTTService(
            api_key=os.environ["OOGAM_API_KEY"],
            settings=OogamSTTService.Settings(language=Language.HI),
        )

    Event handlers, in addition to the usual ``on_connected`` /
    ``on_disconnected`` / ``on_connection_error``:

    * ``on_language_changed(service, from_code, to_code, reason)`` — the
      session switched language; ``reason`` is ``"auto"`` or ``"client"``.
      Use it to switch your TTS voice too.
    * ``on_language_hint(service, detected, confidence)`` — Oogam thinks the
      caller is speaking another language (sent with or without auto-switch).
    """

    Settings = OogamSTTSettings
    _settings: Settings

    _CONNECTION_TIMEOUT = 10.0

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = DEFAULT_REALTIME_URL,
        finalize_on_vad_stop: bool = True,
        finalize_hold_ms: int = DEFAULT_FINALIZE_HOLD_MS,
        settings: Settings | None = None,
        ttfs_p99_latency: float | None = OOGAM_TTFS_P99,
        **kwargs,
    ):
        """Initialize the service.

        Args:
            api_key: An Oogam API key (``sk-setu-…``) with the NAAD product on.
            base_url: The realtime socket URL.
            finalize_on_vad_stop: Send ``finalize`` when Pipecat's VAD reports
                the user stopped speaking. Turn it off only to let Oogam's own
                end-of-turn detection decide (slower).
            finalize_hold_ms: After a VAD stop, wait this long before
                finalizing, and skip the finalize if the caller carries on, so
                a breath inside a sentence does not split its transcript. A
                pause :class:`OogamSmartTurnStopStrategy` judges final is
                finalized at once. 0 finalizes at every VAD stop (0.1.x).
            settings: Runtime-updatable settings.
            ttfs_p99_latency: P99 seconds from speech end to final transcript.
            **kwargs: Passed to :class:`WebsocketSTTService`.
        """
        default_settings = self.Settings(
            model=None,
            language=Language.HI,
            vad_end_silence_ms=None,
            auto_switch=False,
            candidates=None,
            min_confidence=None,
        )
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            settings=default_settings,
            ttfs_p99_latency=ttfs_p99_latency,
            **kwargs,
        )
        if not api_key:
            raise ValueError("OogamSTTService needs an api_key")
        # Fail at construction, not on first connect, for a language Oogam
        # does not serve.
        self._language_code()
        self._api_key = api_key
        self._base_url = base_url
        self._finalize_on_vad_stop = finalize_on_vad_stop
        self._finalize_hold = max(0, finalize_hold_ms) / 1000
        self._hold_task: asyncio.Task | None = None
        # One finalize per pause: set when it is sent, cleared when speech resumes.
        self._finalized_this_pause = False
        # For spotting the caller carrying on during a hold (see _watch_for_resume).
        self._vad_speaking = False
        self._speech_rms = 0.0
        self._loud_secs = 0.0
        self._receive_task: asyncio.Task | None = None
        self._ready = asyncio.Event()
        self._session: dict[str, Any] = {}
        # Text already pushed for the current utterance, so a re-cut
        # (`replace`) pushes only what is new instead of repeating it.
        self._utterance_text = ""

        self._register_event_handler("on_language_changed")
        self._register_event_handler("on_language_hint")

    # ── configuration ──────────────────────────────────────────────────────

    @property
    def send_sample_rate(self) -> int:
        """Oogam takes 16 kHz; input at any other rate is resampled."""
        return OOGAM_STT_SAMPLE_RATE

    def can_generate_metrics(self) -> bool:
        """Report TTFB and usage metrics."""
        return True

    def language_to_service_language(self, language: Language) -> str | None:
        """Map a Pipecat ``Language`` to Oogam's realtime short code."""
        return to_realtime_code(language)

    def _language_code(self) -> str:
        code = to_realtime_code(self._settings.language)
        if not code:
            raise ValueError(
                f"Oogam does not serve language '{self._settings.language}'. "
                "Use a short code such as hi, gu, ta or en-IN."
            )
        return code

    def _candidate_codes(self) -> list[str]:
        cands = self._settings.candidates if is_given(self._settings.candidates) else None
        out = []
        for c in cands or []:
            code = to_realtime_code(c)
            if code and code not in out:
                out.append(code)
        return out

    def _auto_switch_on(self) -> bool:
        return is_given(self._settings.auto_switch) and bool(self._settings.auto_switch)

    def _build_url(self) -> str:
        params: dict[str, Any] = {"intent": "transcription", "language": self._language_code()}
        vad = self._settings.vad_end_silence_ms
        if is_given(vad) and vad:
            params["vad_end_silence_ms"] = int(vad)
        if self._auto_switch_on():
            params["auto_switch"] = "true"
            cands = self._candidate_codes()
            if cands:
                params["candidates"] = ",".join(cands)
            conf = self._settings.min_confidence
            if is_given(conf) and conf is not None:
                params["min_confidence"] = conf
        sep = "&" if "?" in self._base_url else "?"
        return f"{self._base_url}{sep}{urlencode(params)}"

    async def _update_settings(self, delta: STTSettings) -> dict[str, Any]:
        """Apply a settings change on the live session — no reconnect needed."""
        changed = await super()._update_settings(delta)
        if not changed or not self._is_websocket_open():
            return changed
        if {"language", "auto_switch", "candidates", "min_confidence"} & changed.keys():
            frame: dict[str, Any] = {"type": "set_lang", "value": self._language_code()}
            if {"auto_switch", "candidates", "min_confidence"} & changed.keys():
                frame["auto_switch"] = self._auto_switch_on()
                if self._auto_switch_on():
                    frame["candidates"] = self._candidate_codes()
                    conf = self._settings.min_confidence
                    if is_given(conf) and conf is not None:
                        frame["min_confidence"] = conf
            await self._send_json(frame)
        if "vad_end_silence_ms" in changed:
            vad = self._settings.vad_end_silence_ms
            if is_given(vad) and vad:
                await self._send_json({"type": "session.update", "vad_end_silence_ms": int(vad)})
        return changed

    # ── lifecycle ──────────────────────────────────────────────────────────

    async def setup(self, setup: FrameProcessorSetup):
        """Set up and connect."""
        await super().setup(setup)
        await self._connect()

    async def _connect(self):
        await super()._connect()
        await self._connect_websocket()
        # Started even when the first connect failed: the receive loop is what
        # retries a transient failure. A permanent one (bad key, bad language)
        # has already marked the service unusable, which stops the retries.
        if not self._receive_task:
            self._receive_task = self.create_task(self._receive_task_handler(self._report_error))

    async def _disconnect(self):
        await super()._disconnect()
        await self._cancel_hold()
        if self._receive_task:
            await self.cancel_task(self._receive_task)
            self._receive_task = None
        await self._disconnect_websocket()

    async def _connect_websocket(self):
        try:
            if self._websocket and self._websocket.state is State.OPEN:
                return
            self._ready.clear()
            self._utterance_text = ""
            url = self._build_url()
            logger.debug(f"{self} connecting to {url}")
            self._websocket = await self._websocket_connect(
                url,
                additional_headers={"Authorization": f"Bearer {self._api_key}"},
                max_size=2**20,
            )
        except InvalidStatus as e:
            self._websocket = None
            status = e.response.status_code
            detail = _rejection_detail(e)
            category = _PERMANENT_STATUS.get(status)
            if category is not None:
                await self.push_error(
                    error_msg=f"Oogam refused the transcription session ({status}): {detail}",
                    exception=e,
                    category=category,
                    force_treat_as_permanent=True,
                )
            else:
                await self.push_error(
                    error_msg=f"Oogam is busy ({status}): {detail}",
                    exception=e,
                    category=ErrorCategory.RATE_LIMIT if status == 429 else ErrorCategory.SERVER,
                )
            await self._call_event_handler("on_connection_error", detail)
        except Exception as e:
            self._websocket = None
            await self.push_error(error_msg=f"Unable to connect to Oogam STT: {e}", exception=e)
            await self._call_event_handler("on_connection_error", str(e))

    async def _disconnect_websocket(self):
        try:
            if self._websocket:
                await self._websocket.close()
        except Exception as e:
            logger.debug(f"{self} error closing websocket: {e}")
        finally:
            self._websocket = None
            self._ready.clear()
            await self._call_event_handler("on_disconnected")

    def _is_websocket_open(self) -> bool:
        return self._websocket is not None and self._websocket.state is State.OPEN

    async def _send_json(self, obj: dict[str, Any]):
        if self._is_websocket_open():
            await self._websocket.send(json.dumps(obj))

    # ── audio in ───────────────────────────────────────────────────────────

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        """Send 16 kHz PCM16 audio to Oogam."""
        if audio:
            await self._watch_for_resume(audio)
        if audio and self._is_websocket_open():
            try:
                await self._websocket.send(audio)
            except Exception as e:
                await self.push_error(error_msg=f"Oogam STT send failed: {e}", exception=e)
        yield None

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Finalize the turn when the caller has stopped — not at every breath."""
        if isinstance(frame, OogamTurnCompleteFrame):
            # Smart Turn says this pause ends the turn: no reason to wait.
            if self._finalize_on_vad_stop:
                await self._finalize_now()
            return  # consumed here; it only exists to reach this service
        await super().process_frame(frame, direction)
        if not self._finalize_on_vad_stop:
            return
        if isinstance(frame, VADUserStartedSpeakingFrame):
            self._vad_speaking = True
            await self._cancel_hold()  # the caller carried on: one utterance
            self._finalized_this_pause = False
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            self._vad_speaking = False
            self._loud_secs = 0.0
        if isinstance(frame, VADUserStoppedSpeakingFrame) and not self._finalized_this_pause:
            if self._finalize_hold <= 0:
                await self._finalize_now()
            elif not self._hold_task:
                self._hold_task = self.create_task(self._finalize_after_hold(), f"{self}::finalize_hold")

    async def _finalize_after_hold(self):
        await asyncio.sleep(self._finalize_hold)
        self._hold_task = None  # finishing normally: nothing left to cancel
        await self._finalize_now()

    async def _finalize_now(self):
        await self._cancel_hold()
        if self._finalized_this_pause or not self._is_websocket_open():
            return
        self._finalized_this_pause = True
        self.request_finalize()
        await self._send_json({"type": "finalize"})

    async def _watch_for_resume(self, audio: bytes):
        """Learn the caller's speaking level; during a hold, cancel it if they carry on."""
        samples = np.frombuffer(audio[: len(audio) // 2 * 2], dtype=np.int16)
        if not samples.size:
            return
        rms = float(np.sqrt(np.mean(samples.astype(np.float32) ** 2)))
        if self._vad_speaking:
            if rms > _RESUME_MIN_RMS:
                self._speech_rms = rms if not self._speech_rms else 0.9 * self._speech_rms + 0.1 * rms
            return
        if not self._hold_task:
            return
        if rms >= max(_RESUME_MIN_RMS, _RESUME_LEVEL * self._speech_rms):
            self._loud_secs += samples.size / OOGAM_STT_SAMPLE_RATE
            if self._loud_secs >= _RESUME_MIN_SECS:
                logger.debug(f"{self} caller carried on during the hold: not finalizing")
                self._loud_secs = 0.0
                await self._cancel_hold()
        else:
            self._loud_secs = 0.0

    async def _cancel_hold(self):
        if self._hold_task:
            task, self._hold_task = self._hold_task, None
            await self.cancel_task(task)

    # ── events out ─────────────────────────────────────────────────────────

    async def _receive_messages(self):
        if not self._websocket:
            raise Exception("Websocket not connected")
        messages = aiter(self._websocket)
        if not await self._receive_until_confirmed(
            messages, self._ready, self._process_message, self._CONNECTION_TIMEOUT
        ):
            return
        await self._call_event_handler("on_connected")
        async for message in messages:
            await self._process_message(message)

    async def _process_message(self, message: str | bytes):
        if not isinstance(message, str):
            return  # Oogam never sends audio on a transcription session
        try:
            data = json.loads(message)
        except json.JSONDecodeError:
            logger.warning(f"{self} non-JSON message from Oogam: {message[:200]}")
            return
        await self._handle_message(data)

    async def _handle_message(self, data: dict[str, Any]):
        kind = data.get("type")
        if kind == "session.ready":
            self._session = data
            logger.info(
                f"{self} Oogam session ready: language={data.get('language')} "
                f"finalize={data.get('finalize')} auto_switch={data.get('auto_switch')}"
            )
            self._ready.set()
        elif kind == "transcript":
            await self._handle_transcript(data)
        elif kind == "finalize.ack":
            logger.trace(f"{self} finalize ack {data}")
        elif kind == "language_changed":
            logger.info(f"{self} language {data.get('from')} -> {data.get('to')} ({data.get('reason')})")
            # Oogam moved by itself: keep the new language, so a reconnect stays in
            # it and a later request for the old one counts as a change. A change
            # the pipeline asked for is already in the settings.
            if data.get("to") and data.get("reason") != "client":
                self._settings.language = data["to"]
            await self._call_event_handler(
                "on_language_changed", data.get("from"), data.get("to"), data.get("reason")
            )
        elif kind == "lang_hint":
            await self._call_event_handler("on_language_hint", data.get("detected"), data.get("confidence"))
        elif kind == "language_switch_failed":
            logger.warning(f"{self} language switch to {data.get('to')} refused: {data.get('message')}")
        elif kind == "session.update_ack":
            logger.debug(f"{self} end-of-turn now {data.get('vad_end_silence_ms')} ms")
        elif kind == "error":
            code = data.get("code") or "error"
            msg = data.get("message") or "Oogam reported an error"
            category = (
                ErrorCategory.RATE_LIMIT
                if code in ("language_at_capacity", "too_many_sessions", "rate_limit_exceeded")
                else ErrorCategory.INVALID_REQUEST
                if code.startswith("invalid") or code.startswith("unsupported")
                else ErrorCategory.SERVER
            )
            await self.push_error(error_msg=f"Oogam STT {code}: {msg}", category=category)
        else:
            logger.trace(f"{self} ignoring Oogam event {kind}")

    async def _handle_transcript(self, data: dict[str, Any]):
        text = (data.get("text") or "").strip()
        if data.get("from_finalize"):
            self.confirm_finalize()
        if data.get("replace") and self._utterance_text:
            # Oogam re-cut an utterance the caller talked through a pause in:
            # this text supersedes what was already pushed. Push only the part
            # that is new, so the turn does not read the start twice.
            previous = self._utterance_text
            self._utterance_text = text
            if text.lower().startswith(previous.lower()):
                text = text[len(previous):].strip()
        else:
            self._utterance_text = text
        if not text:
            if data.get("from_finalize"):
                await self.stop_ttfb_metrics()
            return
        language = from_realtime_code(data.get("language"))
        await self.emit_stt_usage_metrics()
        await self.push_frame(
            TranscriptionFrame(text, self._user_id, time_now_iso8601(), language, result=data)
        )
        await self._handle_transcription(text, True, language)

    @traced_stt
    async def _handle_transcription(self, transcript: str, is_final: bool, language: Language | None = None):
        """Tracing hook."""
        pass


def _rejection_detail(e: InvalidStatus) -> str:
    try:
        body = json.loads(e.response.body.decode("utf-8"))
        err = body.get("error", {})
        return f"{err.get('code')}: {err.get('message')}"
    except Exception:
        return str(e)
