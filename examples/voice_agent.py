"""A Hindi voice agent on Oogam: Oogam STT → Sutra → Oogam TTS.

Silero VAD and Smart Turn (Pipecat's default turn detector) decide when the
caller has finished; Oogam STT finalizes each turn the moment the VAD hears
the caller stop, so there is no extra wait for Oogam's own end-of-turn
silence. The caller can speak Hindi or English and change between them. When the
caller leaves, the pipeline — and its Oogam session, billed per second — ends at
once.

    pip install "pipecat-ai[runner,webrtc,silero]" pipecat-oogam
    OOGAM_API_KEY=sk-setu-… python examples/voice_agent.py

Then open the URL it prints and talk.
"""

import os

import aiohttp
from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import LLMRunFrame, TTSUpdateSettingsFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.transcriptions.language import Language
from pipecat.transports.base_transport import TransportParams
from pipecat.workers.runner import WorkerRunner

from pipecat_oogam import OogamLLMService, OogamSTTService, OogamTTSService

SYSTEM_PROMPT = (
    "You are a helpful voice assistant for an Indian bank. Answer in the language "
    "the caller is speaking, in one or two short spoken sentences. No lists, no "
    "markdown — everything you write is read aloud. You have a woman's voice, so in "
    "Hindi say 'कर सकती हूँ', never 'कर सकता हूँ'."
)


async def run_bot(transport, runner_args: RunnerArguments):
    api_key = os.environ["OOGAM_API_KEY"]

    async with aiohttp.ClientSession() as session:
        stt = OogamSTTService(
            api_key=api_key,
            settings=OogamSTTService.Settings(
                language=Language.HI,
                # The languages the caller may speak.
                auto_switch=True,
                candidates=[Language.HI, Language.EN_IN],
            ),
        )
        llm = OogamLLMService(
            api_key=api_key,
            settings=OogamLLMService.Settings(system_instruction=SYSTEM_PROMPT),
        )
        tts = OogamTTSService(
            api_key=api_key,
            aiohttp_session=session,
            settings=OogamTTSService.Settings(voice="aditi", language=Language.HI),
        )

        context = LLMContext()
        aggregators = LLMContextAggregatorPair(
            context,
            # Smart Turn v3 is the default stop strategy; the VAD feeds it.
            user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer()),
        )

        pipeline = Pipeline(
            [
                transport.input(),
                stt,
                aggregators.user(),
                llm,
                tts,
                transport.output(),
                aggregators.assistant(),
            ]
        )
        worker = PipelineWorker(
            pipeline,
            params=PipelineParams(enable_metrics=True, enable_usage_metrics=True),
            idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
        )

        @stt.event_handler("on_language_changed")
        async def on_language_changed(service, from_code, to_code, reason):
            # Oogam moved the session to another language: move the voice too.
            # (Hindi and English are both understood without such a move.)
            logger.info(f"caller switched {from_code} -> {to_code}")
            await worker.queue_frame(
                TTSUpdateSettingsFrame(delta=OogamTTSService.Settings(language=to_code))
            )

        @transport.event_handler("on_client_connected")
        async def on_client_connected(transport, client):
            context.add_message({"role": "user", "content": "Greet the caller briefly in Hindi."})
            await worker.queue_frames([LLMRunFrame()])

        @transport.event_handler("on_client_disconnected")
        async def on_client_disconnected(transport, client):
            # Without this the pipeline, and its Oogam session, stay open until
            # Pipecat's idle timeout.
            await worker.cancel()

        runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
        await runner.add_workers(worker)
        await runner.run()


async def bot(runner_args: RunnerArguments):
    transport = await create_transport(
        runner_args,
        {"webrtc": lambda: TransportParams(audio_in_enabled=True, audio_out_enabled=True)},
    )
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
