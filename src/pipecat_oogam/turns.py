"""Smart Turn that tells Oogam STT when a pause really ends the caller's turn.

Pipecat's VAD reports a stop after ~0.2 s of silence — inside a sentence as
often as at the end of one. Oogam transcribes each finalized stretch of audio
on its own, so finalizing at every breath splits a sentence and the second
half is heard without its context (measured: "नमस्ते मुझे अपने | खाते का …"
came back as "… | cup balance …").

``OogamSTTService`` therefore holds a finalize for ``finalize_hold_ms`` after a
VAD stop and drops it if the caller carries on. This stop strategy — Pipecat's
own Smart Turn v3 strategy, unchanged — additionally pushes an
``OogamTurnCompleteFrame`` upstream the moment Smart Turn judges a pause to be
the end of the turn, and the STT finalizes at once. Complete sentences stay as
fast as before; pauses Smart Turn calls unfinished no longer split them.

    from pipecat.turns.user_turn_strategies import UserTurnStrategies
    from pipecat_oogam import OogamSmartTurnStopStrategy

    LLMUserAggregatorParams(
        vad_analyzer=SileroVADAnalyzer(),
        user_turn_strategies=UserTurnStrategies(stop=[OogamSmartTurnStopStrategy()]),
    )
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from pipecat.audio.turn.base_turn_analyzer import EndOfTurnState
from pipecat.audio.turn.smart_turn.base_smart_turn import SmartTurnParams
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.frames.frames import SystemFrame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy


@dataclass
class OogamTurnCompleteFrame(SystemFrame):
    """Smart Turn judged the caller's pause to be the end of the turn.

    Pushed upstream by :class:`OogamSmartTurnStopStrategy`; ``OogamSTTService``
    consumes it and finalizes the turn immediately.
    """


class _SignallingSmartTurn(LocalSmartTurnAnalyzerV3):
    """Smart Turn v3 that reports each COMPLETE verdict through a callback."""

    def __init__(self, on_complete: Callable[[], Awaitable[None]], **kwargs):
        super().__init__(**kwargs)
        self._on_complete = on_complete

    async def analyze_end_of_turn(self):
        state, metrics = await super().analyze_end_of_turn()
        if state == EndOfTurnState.COMPLETE:
            await self._on_complete()
        return state, metrics


class OogamSmartTurnStopStrategy(TurnAnalyzerUserTurnStopStrategy):
    """Pipecat's Smart Turn v3 stop strategy, wired to finalize Oogam STT.

    Turn-taking is exactly Pipecat's default; the only addition is the
    upstream ``OogamTurnCompleteFrame`` on each COMPLETE verdict.
    """

    def __init__(
        self,
        *,
        max_wait: float = 3.0,
        smart_turn_params: SmartTurnParams | None = None,
        **kwargs,
    ):
        """Initialize the strategy.

        Args:
            max_wait: Seconds of silence after which the turn ends even when
                Smart Turn thinks the caller is not finished (Smart Turn's
                ``stop_secs``; Pipecat's default is 3). Ignored when
                ``smart_turn_params`` is given.
            smart_turn_params: Full Smart Turn parameters, if you need more
                than ``max_wait``.
            **kwargs: Passed to :class:`TurnAnalyzerUserTurnStopStrategy`.
        """
        params = smart_turn_params or SmartTurnParams(stop_secs=max_wait)
        super().__init__(turn_analyzer=_SignallingSmartTurn(self._turn_complete_now, params=params), **kwargs)

    async def _turn_complete_now(self):
        await self.push_frame(OogamTurnCompleteFrame(), FrameDirection.UPSTREAM)
