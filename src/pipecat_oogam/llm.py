"""Oogam Sutra for Pipecat.

``/v1/chat/completions`` is OpenAI-compatible, so this is Pipecat's OpenAI
service pointed at Oogam with ``sutra-conversation`` as the model. Sutra's
reasoning is stripped server-side, on streaming and non-streaming calls alike,
so only the answer reaches your TTS.
"""

from __future__ import annotations

from pipecat.services.openai.llm import OpenAILLMService

DEFAULT_API_URL = "https://platform.oogam.ai/v1"
DEFAULT_MODEL = "sutra-conversation"


class OogamLLMService(OpenAILLMService):
    """Sutra, Oogam's conversation model.

    Example::

        llm = OogamLLMService(api_key=os.environ["OOGAM_API_KEY"])
    """

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = DEFAULT_API_URL,
        settings: OpenAILLMService.Settings | None = None,
        **kwargs,
    ):
        """Initialize the service.

        Args:
            api_key: An Oogam API key (``sk-setu-…``).
            base_url: The REST API base, ending in ``/v1``.
            settings: Runtime-updatable settings; ``model`` defaults to
                ``sutra-conversation``.
            **kwargs: Passed to :class:`OpenAILLMService`.
        """
        merged = OpenAILLMService.Settings(model=DEFAULT_MODEL)
        if settings is not None:
            merged.apply_update(settings)
        super().__init__(api_key=api_key, base_url=base_url, settings=merged, **kwargs)
