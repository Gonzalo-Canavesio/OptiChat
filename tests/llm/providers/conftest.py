from collections.abc import Iterator

import httpx
import pytest

from optichat.llm.providers import litellm_map


@pytest.fixture
def known_models(request, monkeypatch):
    """LiteLLM's model map becomes the `MODEL_COST` of the test module, so tests
    never depend on the map shipped with the installed LiteLLM."""
    monkeypatch.setattr(litellm_map.litellm, "model_cost", request.module.MODEL_COST)


class FakeServer:
    """Answers every request sent through `client` with `response`, and keeps the
    requests it received in `requests`."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.response = httpx.Response(200, json={})
        self.client = httpx.Client(transport=httpx.MockTransport(self._handle))

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.response


@pytest.fixture
def server() -> Iterator[FakeServer]:
    fake = FakeServer()
    yield fake
    fake.client.close()
