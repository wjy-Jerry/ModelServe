"""Single-active-request Transformers baseline for the normalized streaming benchmark."""
import argparse
import asyncio
import json
import threading

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, StoppingCriteria
import uvicorn


class Request(BaseModel):
    model: str
    prompt: list[int] = Field(min_length=1, max_length=3072)
    max_tokens: int = Field(gt=0, le=512)
    temperature: float = 0
    stream: bool = True
    ignore_eos: bool = True


class Aborted(StoppingCriteria):
    def __init__(self, event):
        self.event = event

    def __call__(self, input_ids, scores, **kwargs):
        return torch.full((input_ids.shape[0],), self.event.is_set(), device=input_ids.device)


class Streamer:
    def __init__(self, notify, tokenizer):
        self.notify = notify
        self.tokenizer = tokenizer
        self.initial = True
        self.ids = []
        self.sent = ""

    def put(self, value):
        if self.initial:
            self.initial = False
            return
        token = value.reshape(-1).tolist()[0]
        self.ids.append(token)
        text = self.tokenizer.decode(self.ids, skip_special_tokens=True,
                                     clean_up_tokenization_spaces=False)
        complete = text.rstrip("\ufffd")
        delta = complete[len(self.sent):]
        self.sent = complete
        self.notify({"choices": [{"text": delta, "token_ids": [token]}]})

    def end(self):
        pass


def app_for(model, tokenizer):
    app = FastAPI()
    admission = asyncio.Semaphore(1)

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.post("/v1/completions")
    async def complete(body: Request):
        if body.model != "qwen-local" or not body.stream or not body.ignore_eos or body.temperature != 0:
            raise HTTPException(400, "Baseline accepts greedy streaming with fixed output token budgets")
        if len(body.prompt) + body.max_tokens > 3072:
            raise HTTPException(400, "Context budget exceeded")

        async def stream():
            async with admission:
                queue = asyncio.Queue()
                loop = asyncio.get_running_loop()
                abort = threading.Event()
                streamer = Streamer(lambda event: loop.call_soon_threadsafe(queue.put_nowait, event), tokenizer)

                def run():
                    try:
                        with torch.inference_mode():
                            input_ids = torch.tensor([body.prompt], device="cuda")
                            config = GenerationConfig(do_sample=False, use_cache=True,
                                                      max_new_tokens=body.max_tokens, eos_token_id=None,
                                                      pad_token_id=tokenizer.eos_token_id)
                            model.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                                           generation_config=config, streamer=streamer,
                                           stopping_criteria=[Aborted(abort)])
                        streamer.notify({"choices": [], "usage": {"completion_tokens": len(streamer.ids),
                                                                 "prompt_tokens": len(body.prompt)}})
                    except torch.OutOfMemoryError:
                        streamer.notify({"error": "CUDA out of memory"})
                    except Exception:
                        streamer.notify({"error": "Transformers generation failed"})
                        raise
                    finally:
                        streamer.notify(None)

                worker = asyncio.create_task(asyncio.to_thread(run))
                try:
                    while (message := await queue.get()) is not None:
                        yield "data: " + json.dumps(message) + "\n\n"
                    yield "data: [DONE]\n\n"
                finally:
                    abort.set()
                    # Release admission after the worker observes cancellation.
                    import anyio
                    with anyio.CancelScope(shield=True):
                        await worker

        return StreamingResponse(stream(), media_type="text/event-stream")

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--port", type=int, default=18093)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, local_files_only=True,
                                               dtype=torch.float16).to("cuda").eval()
    print(f"PyTorch {torch.__version__}; CUDA {torch.version.cuda}; device={torch.cuda.get_device_name()}; FP16", flush=True)
    uvicorn.run(app_for(model, tokenizer), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
