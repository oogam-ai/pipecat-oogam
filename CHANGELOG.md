# Changelog

## 0.2.3 — not released yet

Ready for the public repository. Apart from the language change below, the services work as in 0.2.2.

- The example agent and the README no longer use calls that Pipecat removes in
  2.0: `WorkerRunner` instead of `PipelineRunner`, and `system_instruction` on the
  LLM service instead of a system message in the context.
- README: which language changes `auto_switch` follows today. Hindi and English
  are both understood without a switch; Hindi to Tamil, Bengali and Marathi is
  not followed any more.
- After an automatic language change, `OogamSTTService` keeps the new language: a
  reconnect stays in it, and asking for the first language again works.
- The example agent uses feminine Hindi forms, to match its voice.
- `OogamTTSService` can also be imported as `OogamHttpTTSService`, the name
  Pipecat's convention gives a TTS over HTTP.
- The support address is support@oogam.ai.

Tested with Pipecat 1.16.0 and 1.19.0.

## 0.2.2 — 2026-12-26

Ready for Oogam's limit on requests at the same time (live since 26 December
2026): a speech request can wait up to 8 seconds for a place, then gets a 429.

- `OogamTTSService`: an agent no longer stays silent for the rest of the call
  after three refused replies in a row. Pipecat stops using a service after
  three silent replies; a 429 passes, so it does not count any more.
- `OogamTTSService`: a refused last sentence ends the reply at once. Before,
  Pipecat waited 5 seconds and held the next reply back for that long.
- `OogamTTSService`: `stop_frame_timeout_s` is 13 seconds by default (was 5).
  With Pipecat 1.16 and 1.17 a sentence that waited longer than 5 seconds was
  reported as "completed with no audio" although it was spoken later, and a
  `TTSSpeakFrame` was missing in what the model knows it has said.
- Refused sentences carry an error category: `rate_limit` for 429, `quota` for
  402.
- README: how many requests run at the same time, and what each service does
  with a 429 and a 402.

Tested with Pipecat 1.16.0 and 1.19.0.

## 0.2.1 — 2026-11-15

The agent no longer goes silent when a reply is not in the TTS language's script.

- `OogamTTSService`: Oogam speaks a text only in a language written in its
  script and refuses it otherwise ("text is predominantly Tamil script but
  language=HIN expects Devanagari"). A sentence that is not in the script of
  the configured language — after the caller switched language, or when the
  LLM slipped another script into its reply — is now spoken in the language
  that script belongs to, with the same voice. Before, it ended in an
  `ErrorFrame` and the caller heard nothing. New `auto_language` argument
  (default on); Latin text is always spoken in the configured language.
- `OogamTTSService`: error frames carry Oogam's `code: message` instead of the
  raw JSON body.
- Example and README: the TTS language is updated with the caller's short code
  (no "not a recognized Language code" log line); the example follows Hindi →
  English; which switches `auto_switch` follows today; why to cancel the
  pipeline when the caller disconnects; request limits; the SUTRA product for
  `OogamLLMService`.
- Verified on Python 3.11–3.14.

## 0.2.0 — 2026-11-14

Accuracy: a breath inside a sentence no longer splits its transcript.

- `OogamSTTService` holds the finalize after a VAD stop for `finalize_hold_ms`
  (default 400) and drops it if the caller carries on — detected from Pipecat's
  VAD or, sooner, from the audio itself. Finalizing at every 0.2 s VAD stop made
  Oogam transcribe each half on its own; measured on the live engine, Hindi
  sentences with a 350 ms breath came back split 6 of 6 times and digits were
  lost ("नौ आठ सात"); with 0.2 they came back whole 6 of 6, for ~0.15–0.25 s on
  the reply. `finalize_hold_ms=0` restores 0.1 behaviour.
- New `OogamSmartTurnStopStrategy`: Pipecat's Smart Turn v3 stop strategy that
  also pushes an `OogamTurnCompleteFrame` upstream when Smart Turn judges a
  pause to be the end of the turn, so the STT finalizes at once — reply speed as
  in 0.1, breaths kept whole wherever Smart Turn calls them unfinished.
  `max_wait` sets Smart Turn's `stop_secs`.
- Depends on `numpy` (already a Pipecat dependency) explicitly.

## 0.1.1 — 2026-11-13

Documentation only; the code is unchanged from 0.1.0.

- The install command for the example agent asked for a Pipecat extra,
  `local-smart-turn-v3`, that Pipecat 1.16 does not have, so pip printed a
  warning. It is now `pip install "pipecat-ai[runner,webrtc,silero]"
  pipecat-oogam`. Smart Turn v3 ships with Pipecat itself and needs no extra.

## 0.1.0 — 2026-11-12

First release. Tested with Pipecat v1.16.0.

- `OogamSTTService` — streaming speech-to-text over
  `wss://platform.oogam.ai/v1/realtime?intent=transcription`. Sends `finalize`
  when Pipecat's VAD reports the user stopped speaking, and Oogam confirms it,
  so transcripts are marked finalized for Pipecat's TTFB metrics. Optional
  `auto_switch` follows a caller who changes language (`on_language_changed`
  event). Language changes through `STTUpdateSettingsFrame` apply live, without
  reconnecting.
- `OogamTTSService` — streaming text-to-speech from `POST /v1/audio/speech`
  (`stream: true`, `response_format: "pcm"`, 24 kHz).
- `OogamLLMService` — Sutra (`sutra-conversation`) through Pipecat's OpenAI
  service. Function calling is not supported by the endpoint yet.
- Language helpers mapping Pipecat `Language` values to Oogam's realtime and
  speech codes.
