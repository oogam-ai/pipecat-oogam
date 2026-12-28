"""Oogam speech services for Pipecat: streaming STT, streaming TTS and Sutra."""

from pipecat_oogam._version import __version__
from pipecat_oogam.languages import (
    SUPPORTED_REALTIME_CODES,
    from_realtime_code,
    to_realtime_code,
    to_tts_code,
)
from pipecat_oogam.llm import OogamLLMService
from pipecat_oogam.stt import OogamSTTService, OogamSTTSettings
from pipecat_oogam.tts import OogamHttpTTSService, OogamTTSService, OogamTTSSettings
from pipecat_oogam.turns import OogamSmartTurnStopStrategy, OogamTurnCompleteFrame

__all__ = [
    "__version__",
    "OogamHttpTTSService",
    "OogamLLMService",
    "OogamSmartTurnStopStrategy",
    "OogamSTTService",
    "OogamSTTSettings",
    "OogamTTSService",
    "OogamTTSSettings",
    "OogamTurnCompleteFrame",
    "SUPPORTED_REALTIME_CODES",
    "from_realtime_code",
    "to_realtime_code",
    "to_tts_code",
]
