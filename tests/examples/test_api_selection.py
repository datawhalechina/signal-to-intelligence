"""Service selection is explicit and never falls back across providers."""
import os
from types import SimpleNamespace

import pytest


SCRIPT = "code/ch05_llm_basics/llm_api_demo.py"


@pytest.fixture
def api(load_code_module, monkeypatch):
    module = load_code_module(SCRIPT)
    for name in tuple(os.environ):
        if name.endswith("_API_KEY") or name.startswith(("LLM_PROVIDER", "LOCAL_LLM_", "OLLAMA_")):
            monkeypatch.delenv(name, raising=False)
    module._OPENAI_AVAILABLE = True
    constructed, requests = [], []

    class FakeOpenAI:
        def __init__(self, **kwargs):
            self.options = kwargs
            constructed.append(self)
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.complete))

        def complete(self, **kwargs):
            requests.append(kwargs)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="mock answer"))])

    monkeypatch.setattr(module, "OpenAI", FakeOpenAI, raising=False)
    return module, constructed, requests


def test_default_uses_only_local_even_with_remote_keys(api, monkeypatch):
    module, clients, requests = api
    for key in ("OPENAI_API_KEY", "DEEPSEEK_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.setenv(key, "fake-key")
    client, model = module.get_client()
    assert client.options == {"api_key": "local", "base_url": "http://localhost:11434/v1"}
    assert model == "qwen2.5:7b" and len(clients) == 1 and not requests
    # No models.list discovery probe: FakeOpenAI intentionally has no models attribute.


@pytest.mark.parametrize("provider", ["deepseek", "dashscope", "zhipu", "openai"])
def test_explicit_provider_ignores_other_credentials(api, monkeypatch, provider):
    module, clients, requests = api
    for key, _, _ in module.REMOTE_SERVICES.values():
        monkeypatch.setenv(key, "fake-" + key)
    client, model = module.get_client(provider)
    key, url, expected_model = module.REMOTE_SERVICES[provider]
    assert client.options == {"api_key": "fake-" + key, "base_url": url}
    assert model == expected_model and len(clients) == 1 and not requests


def test_cli_provider_overrides_environment(api, monkeypatch):
    module, clients, _ = api
    monkeypatch.setenv("LLM_PROVIDER", "deepseek")
    monkeypatch.setenv("OPENAI_API_KEY", "fake-key")
    assert module.main(["--provider", "openai"]) == 0
    assert len(clients) == 1 and clients[0].options["base_url"] == "https://api.openai.com/v1"


def test_environment_can_select_service(api, monkeypatch):
    module, clients, _ = api
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "fake-key")
    assert module.get_client()[1] == "gpt-4o-mini" and len(clients) == 1


def test_missing_selected_key_does_not_use_another_provider(api, monkeypatch):
    module, clients, _ = api
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fake-key")
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        module.get_client("openai")
    assert not clients


def test_local_failure_stops_without_cloud_fallback(api, monkeypatch, capsys):
    module, clients, requests = api
    monkeypatch.setenv("OPENAI_API_KEY", "do-not-print-this-key")
    calls = []

    def fail(client, model):
        calls.append(model)
        raise RuntimeError("do-not-print-this-key")

    monkeypatch.setattr(module, "demo_basic_api_call", fail)
    assert module.main(["--provider", "local"]) == 1
    assert calls == ["qwen2.5:7b"] and len(clients) == 1 and not requests
    output = capsys.readouterr().out
    assert "不切换到其他服务" in output and "do-not-print-this-key" not in output


def test_local_configuration_precedes_ollama_aliases(api, monkeypatch):
    module, _, _ = api
    monkeypatch.setenv("LOCAL_LLM_BASE_URL", "http://localhost:8000/v1")
    monkeypatch.setenv("LOCAL_LLM_MODEL", "cached-model")
    monkeypatch.setenv("LOCAL_LLM_API_KEY", "fake-local-key")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("OLLAMA_MODEL", "other-model")
    client, model = module.get_client("local")
    assert client.options["base_url"] == "http://localhost:8000/v1" and model == "cached-model"
    assert client.options["api_key"] == "fake-local-key"


def test_invalid_selection_or_missing_sdk_does_not_fallback(api, monkeypatch):
    module, clients, _ = api
    with pytest.raises(ValueError, match="Unknown provider"):
        module.get_client("auto")
    module._OPENAI_AVAILABLE = False
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-key")
    with pytest.raises(RuntimeError, match="Install API dependencies"):
        module.get_client("local")
    assert not clients
    assert module.get_client("anthropic") == (None, "anthropic")


def test_anthropic_requires_its_own_key(api):
    module, clients, _ = api
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        module.get_client("anthropic")
    assert not clients
