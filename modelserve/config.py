"""Model aliases, immutable revisions, and request limits."""
import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, Field, HttpUrl, model_validator

Positive = Annotated[int, Field(gt=0)]
Seconds = Annotated[float, Field(gt=0, allow_inf_nan=False)]


class Backend(BaseModel):
    base_url: HttpUrl
    model: str
    health_path: str = "/health"
    kind: Literal["llama.cpp", "vllm", "sglang", "transformers", "openai"] = "llama.cpp"


class Model(BaseModel):
    revision: str
    endpoints: list[Backend] = Field(min_length=1)
    concurrency: Positive = 2
    queue: int = Field(default=8, ge=0)
    max_output: Positive = 512


class Settings(BaseModel):
    models: dict[str, Model] = Field(min_length=1)
    queue_timeout: Seconds = 5
    request_timeout: Seconds = 60
    connect_timeout: Seconds = 2
    health_timeout: Seconds = 2
    requests_per_minute: Positive = 120
    daily_output_limit: Positive = 100_000
    breaker_threshold: Positive = 3
    breaker_reset: Seconds = 15
    idempotency_ttl: Seconds = 86_400
    db: Path = Path("runtime/modelserve.sqlite")

    @model_validator(mode="after")
    def timeout_order(self):
        if self.idempotency_ttl <= self.request_timeout + self.queue_timeout:
            raise ValueError("idempotency_ttl must exceed the maximum request lifetime")
        return self

    @classmethod
    def load(cls, path):
        return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))
