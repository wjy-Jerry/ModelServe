"""Small synchronous client for ModelServe's OpenAI-compatible endpoints."""
import json

import httpx


class ModelServe:
    def __init__(self, url="http://127.0.0.1:8000", api_key=None, timeout=60):
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.http = httpx.Client(base_url=url.rstrip("/"), headers=headers, timeout=timeout,
                                 trust_env=False)

    def models(self):
        response = self.http.get("/v1/models")
        response.raise_for_status()
        return response.json()["data"]

    def complete(self, model, messages, *, idempotency_key=None, **options):
        headers = {"Idempotency-Key": idempotency_key} if idempotency_key else {}
        response = self.http.post("/v1/chat/completions",
                                  json={**options, "model": model, "messages": messages, "stream": False},
                                  headers=headers)
        response.raise_for_status()
        return response.json()

    def stream(self, model, messages, **options):
        payload = {**options, "model": model, "messages": messages, "stream": True}
        with self.http.stream("POST", "/v1/chat/completions", json=payload) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if line.startswith("data:"):
                    data = line[5:].strip()
                    if data == "[DONE]":
                        return
                    event = json.loads(data)
                    if "error" in event:
                        raise RuntimeError(event["error"]["message"])
                    yield event
        raise RuntimeError("ModelServe stream ended before its terminal event")

    def close(self):
        self.http.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
