from pipecat_oogam import OogamLLMService


def test_points_openai_service_at_oogam_sutra():
    llm = OogamLLMService(api_key="sk-setu-test")
    assert llm._settings.model == "sutra-conversation"
    assert str(llm._client.base_url).rstrip("/") == "https://platform.oogam.ai/v1"


def test_model_and_base_can_be_overridden():
    llm = OogamLLMService(
        api_key="sk-setu-test",
        base_url="http://localhost:3000/v1",
        settings=OogamLLMService.Settings(model="sutra-conversation", temperature=0.3),
    )
    assert str(llm._client.base_url).rstrip("/") == "http://localhost:3000/v1"
    assert llm._settings.temperature == 0.3
