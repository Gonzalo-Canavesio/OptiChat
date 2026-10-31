import httpx
import pytest

from optichat.frontend import api
from optichat.llm import credentials, profiles


@pytest.fixture
def backend(monkeypatch):
    """Route the API client to a handler; returns the requests it received and the
    responses to give, keyed by "METHOD /path". An exception given as a response is
    raised instead."""
    requests: list[httpx.Request] = []
    responses: dict[str, httpx.Response | Exception] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        response = responses[f"{request.method} {request.url.path}"]
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(
        api,
        "_client",
        httpx.Client(base_url=api.API_BASE_URL, transport=httpx.MockTransport(handler)),
    )
    return requests, responses


@pytest.fixture
def llm_files(tmp_path, monkeypatch):
    """Saved credentials and profiles go to files in tmp_path, which start empty."""
    monkeypatch.setattr(credentials, "CREDENTIALS_FILE", tmp_path / "credentials.yaml")
    monkeypatch.setattr(profiles, "PROFILES_FILE", tmp_path / "profiles.yaml")
