"""Oogam text-to-speech for Pipecat.

Calls ``POST /v1/audio/speech`` with ``stream: true`` and
``response_format: "pcm"``, so audio is played as it is generated: raw 16-bit
little-endian PCM at 24 kHz mono. Pipecat resamples it to the pipeline's
output rate.

Oogam speaks a text only in a language that is written in the text's script.
With ``auto_language`` (on by default) a sentence that is not in the script of
the configured language — a Tamil reply while the TTS is set to Hindi — is
spoken in the language that script belongs to, with the same voice, instead of
being refused and leaving the caller in silence.
"""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from typing import Any

import aiohttp
from loguru import logger

from pipecat.frames.frames import ErrorFrame, Frame
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService
from pipecat.transcriptions.language import Language
from pipecat.utils.errors import ErrorCategory
from pipecat.utils.tracing.service_decorators import traced_tts

from pipecat_oogam.languages import to_tts_code
from pipecat_oogam.scripts import language_for_refusal, language_for_text

DEFAULT_API_URL = "https://platform.oogam.ai/v1"
#: What Oogam streams with ``response_format: "pcm"``.
OOGAM_TTS_SAMPLE_RATE = 24000
#: How long Pipecat waits for the next audio of a reply. When every place for
#: speech of the workspace is taken, a request waits up to 8 s for one, and the
#: first byte then comes ~0.5 s later, or a few seconds under load.
DEFAULT_STOP_FRAME_TIMEOUT_S = 13.0

# Refusals Pipecat should know the reason of. Neither is permanent: the next
# sentence can be spoken when a place is free, or when the wallet is topped up.
_REFUSED = {402: ErrorCategory.QUOTA, 429: ErrorCategory.RATE_LIMIT}


@dataclass
class OogamTTSSettings(TTSSettings):
    """Settings for :class:`OogamTTSService`.

    Parameters:
        model: ``naad-tts-v2`` (default).
        voice: A preset voice id (``aditi``, ``arjun`` …) or a cloned voice id
            from ``GET /v1/voices``.
        language: The language of the text. A Pipecat ``Language`` or an
            Oogam 3-letter code (``HIN``, ``GUJ``, ``ENG``). An unknown code
            falls back to Hindi on Oogam's side, so set this deliberately.
    """


class OogamTTSService(TTSService):
    """Oogam streaming text-to-speech over HTTP.

    Example::

        async with aiohttp.ClientSession() as session:
            tts = OogamTTSService(
                api_key=os.environ["OOGAM_API_KEY"],
                aiohttp_session=session,
                settings=OogamTTSService.Settings(voice="aditi", language=Language.HI),
            )
    """

    Settings = OogamTTSSettings
    _settings: Settings

    def __init__(
        self,
        *,
        api_key: str,
        aiohttp_session: aiohttp.ClientSession,
        base_url: str = DEFAULT_API_URL,
        sample_rate: int | None = None,
        auto_language: bool = True,
        settings: Settings | None = None,
        **kwargs,
    ):
        """Initialize the service.

        Args:
            api_key: An Oogam API key (``sk-setu-…``) with the NAAD product on.
            aiohttp_session: A shared ``aiohttp.ClientSession``.
            base_url: The REST API base, ending in ``/v1``.
            sample_rate: Output sample rate; ``None`` uses the pipeline's.
            auto_language: Speak a sentence that is not written in the script
                of the configured language in the language its script belongs
                to (a Gujarati sentence as Gujarati, an Urdu one as Urdu),
                with the same voice. Oogam refuses such a sentence otherwise.
                Text in Latin letters is always spoken in the configured
                language.
            settings: Runtime-updatable settings.
            **kwargs: Passed to :class:`TTSService`.
        """
        default_settings = self.Settings(model="naad-tts-v2", voice="aditi", language=Language.HI)
        if settings is not None:
            default_settings.apply_update(settings)
        # Pipecat 1.16 and 1.17 end a reply that stays silent this long while the
        # request still runs. A reply that was spoken or refused never waits for
        # it: Pipecat ends the first at its last audio, flush_audio the second.
        kwargs.setdefault("stop_frame_timeout_s", DEFAULT_STOP_FRAME_TIMEOUT_S)
        super().__init__(
            sample_rate=sample_rate,
            push_start_frame=True,
            push_stop_frames=True,
            settings=default_settings,
            **kwargs,
        )
        if not api_key:
            raise ValueError("OogamTTSService needs an api_key")
        self._api_key = api_key
        self._session = aiohttp_session
        self._url = base_url.rstrip("/") + "/audio/speech"
        self._auto_language = auto_language
        self._language_notes: set[tuple[str, str]] = set()
        self._last_request_spoke = False

    def can_generate_metrics(self) -> bool:
        """Report TTFB and usage metrics."""
        return True

    def language_to_service_language(self, language: Language) -> str | None:
        """Map a Pipecat ``Language`` to Oogam's 3-letter speech code."""
        return to_tts_code(language)

    def _language(self) -> str | None:
        """The configured language as Oogam's speech code."""
        return to_tts_code(self._settings.language) or (
            str(self._settings.language) if self._settings.language else None
        )

    def _payload(self, text: str, language: str | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self._settings.model or "naad-tts-v2",
            "input": text,
            "voice": self._settings.voice or "aditi",
            "stream": True,
            "response_format": "pcm",
        }
        language = language or self._language()
        if language:
            payload["language"] = language
        return payload

    def _note_language(self, configured: str, spoken: str) -> None:
        """Say once, per pair, that a sentence was spoken in another language."""
        if (configured, spoken) in self._language_notes:
            return
        self._language_notes.add((configured, spoken))
        logger.info(
            f"{self}: text is not in the script of language={configured}; speaking it as {spoken}. "
            "Update the TTS language with a TTSUpdateSettingsFrame, or pass auto_language=False "
            "to have such text refused instead."
        )

    async def flush_audio(self, context_id: str | None = None):
        """End a reply whose last sentence gave no audio, at once.

        Pipecat calls this when a reply has no more text. It has ended a reply
        by then only if the last sentence was spoken; after a refused one it
        would wait ``stop_frame_timeout_s`` and hold the next reply back.
        """
        if context_id and not self._last_request_spoke:
            await self.remove_audio_context(context_id)

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        """Stream speech for ``text``."""
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        self._last_request_spoke = False
        configured = self._language()
        language = configured
        if self._auto_language and configured:
            # Oogam speaks a text only in a language written in its script.
            language = language_for_text(text, configured)
            if language != configured:
                self._note_language(configured, language)
        try:
            for attempt in range(2):
                async with self._session.post(
                    self._url, json=self._payload(text, language), headers=headers
                ) as response:
                    if response.status != 200:
                        detail = _error_message(await response.text())
                        # The refusal names the script Oogam saw: speak the text in
                        # that script's language, once, rather than stay silent.
                        other = language_for_refusal(detail) if self._auto_language and attempt == 0 else None
                        if other and other != language:
                            self._note_language(language or "", other)
                            language = other
                            continue
                        if response.status == 429:
                            # Pipecat stops using a service after three silent replies
                            # in a row. "Too many at once" passes, so it does not count:
                            # the agent must not stay silent for the rest of the call.
                            self._consecutive_zero_audio_contexts = 0
                        yield ErrorFrame(
                            error=f"Oogam TTS error {response.status}: {detail[:300]}",
                            category=_REFUSED.get(response.status),
                        )
                        return
                    await self.start_tts_usage_metrics(text)
                    content_type = response.headers.get("Content-Type", "")
                    is_wav = "wav" in content_type
                    async for frame in self._stream_audio_frames_from_iterator(
                        _whole_wav_header(response.content.iter_chunked(self.chunk_size)) if is_wav
                        else response.content.iter_chunked(self.chunk_size),
                        strip_wav_header=is_wav,
                        in_sample_rate=None if is_wav else OOGAM_TTS_SAMPLE_RATE,
                        context_id=context_id,
                    ):
                        await self.stop_ttfb_metrics()
                        self._last_request_spoke = True
                        yield frame
                    return
        except Exception as e:
            yield ErrorFrame(error=f"Oogam TTS failed: {e}")
        finally:
            await self.stop_ttfb_metrics()


#: The same class under the name Pipecat's convention gives a TTS over HTTP.
OogamHttpTTSService = OogamTTSService


def _error_message(body: str) -> str:
    """Oogam's error as ``code: message``, or the raw body when it is not JSON."""
    try:
        err = json.loads(body).get("error")
        if isinstance(err, dict):
            code, message = err.get("code"), err.get("message")
            return f"{code}: {message}" if code and message else str(message or code or body)
        if isinstance(err, str):
            return err
    except Exception:
        pass
    return body


async def _whole_wav_header(chunks):
    """Hold bytes back until the first chunk carries the whole 44-byte header.

    Pipecat strips a WAV header from the FIRST chunk only; a server that
    flushes fewer than 44 bytes first would otherwise leak header bytes into
    the audio as a click.
    """
    head = b""
    async for chunk in chunks:
        if head is not None:
            head += chunk
            if len(head) < 44:
                continue
            chunk, head = head, None
        yield chunk
    if head:
        yield head
