
import os
import time
from dataclasses import dataclass

from dotenv import load_dotenv
from ollama import Client

load_dotenv()

MODEL_NAME = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")

DEFAULT_NUM_CTX = 4096
OLLAMA_HOST = os.getenv(
    "OLLAMA_HOST",
    "http://localhost:11434"
)

client = Client(
    host=OLLAMA_HOST,
    timeout=300.0
)


@dataclass
class LLMResponse:
    answer: str
    latency: float
    input_tokens: int
    output_tokens: int


def generate_response(
    system_prompt: str,
    user_prompt: str,
    output_schema: dict | None = None,
    model_name: str = MODEL_NAME,
    num_ctx: int = DEFAULT_NUM_CTX
) -> LLMResponse:

    start_time = time.perf_counter()

    response = client.chat(
        model=model_name,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        options={
            "temperature": 0.0,
            "num_ctx": num_ctx,
            "num_predict": 512
        },
        format=output_schema,
        keep_alive="15m"
    )

    elapsed = time.perf_counter() - start_time

    answer = response.message.content

    if not answer:
        raise RuntimeError("Ollama returned no text")

    return LLMResponse(
        answer=answer,
        latency=elapsed,
        input_tokens=response.prompt_eval_count,
        output_tokens=response.eval_count
    )


if __name__ == "__main__":

    response = generate_response(
        system_prompt="You are a helpful AI tutor.",
        user_prompt="Explain RAG in two sentences."
    )

    print(response.answer)
    print(f"Latency: {response.latency:.2f}s")
    print(f"Input tokens: {response.input_tokens}")
    print(f"Output tokens: {response.output_tokens}")
