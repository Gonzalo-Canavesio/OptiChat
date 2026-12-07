import httpx


def listing(*model_ids: str, kind_field: str = "object") -> httpx.Response:
    """An OpenAI-style model listing; each model tags its kind under `kind_field`
    ("object" for OpenAI-style APIs, "type" for Anthropic)."""
    data = [{"id": model_id, kind_field: "model"} for model_id in model_ids]
    return httpx.Response(200, json={"data": data})
