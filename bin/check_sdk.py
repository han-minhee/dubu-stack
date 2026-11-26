#!/usr/bin/env python3
"""Verify the selected Halo profiles through the OpenAI and Anthropic SDKs."""
import argparse
import json
import math
from pathlib import Path
import time


DEFAULT_EMBEDDING = "qwen3-embedding-0.6b"
EMBEDDING_DIMENSIONS = {DEFAULT_EMBEDDING: 1024, "qwen3-embedding-4b": 2560, "qwen3-embedding-8b": 4096}
UNKNOWN_EMBEDDING = "unlisted-halo-embedding"
SSE_ROUTES = ["chat/completions", "responses", "messages"]


def embeddings(client, model, inputs):
    expected_width = EMBEDDING_DIMENSIONS[model]
    result = client.embeddings.create(model=model, input=inputs, encoding_format="float")
    count = 1 if isinstance(inputs, str) else len(inputs)
    if [row.index for row in result.data] != list(range(count)):
        raise AssertionError(f"{model}: unexpected embedding response indices")
    vectors = [row.embedding for row in result.data]
    for vector in vectors:
        if len(vector) != expected_width or not all(math.isfinite(value) for value in vector):
            raise AssertionError(f"{model}: expected {expected_width} finite components")
        if not math.isclose(math.hypot(*vector), 1.0, abs_tol=0.02):
            raise AssertionError(f"{model}: embedding is not L2-normalized")
    return vectors


def check_embedding(client, model):
    first = "A penguin swims below the ice."
    second = "A compiler checks the syntax of a program."
    one, = embeddings(client, model, first)
    two, = embeddings(client, model, second)
    batch = embeddings(client, model, [second, first])
    tolerance = 0.05
    if math.dist(one, two) <= tolerance or any(
        math.dist(expected, observed) > tolerance for expected, observed in zip((two, one), batch)
    ):
        raise AssertionError(f"{model}: reversed batch does not preserve distinct single-input embeddings")
    return {"dimensions": EMBEDDING_DIMENSIONS[model], "unit_norm": True, "batch_order": True}


def generation_probe(openai, anthropic, model, activation_timeout, status_error, *, exact_model, max_tokens):
    text = "Answer in one word: what is the capital of France?"
    messages = [{"role": "user", "content": text}]
    deadline = time.monotonic() + activation_timeout
    while True:
        try:
            response = openai.chat.completions.create(model=model, messages=messages, max_tokens=max_tokens)
            break
        except status_error as error:
            retry_after = error.response.headers.get("Retry-After", "")
            if (error.status_code != 503 or not retry_after.isdecimal() or len(retry_after) > 6
                    or time.monotonic() + max(1, int(retry_after)) >= deadline):
                raise
            time.sleep(max(1, int(retry_after)))
    assert response.choices[0].message.content
    if exact_model:
        assert response.model == model, (model, response.model)
    with openai.chat.completions.create(model=model, messages=messages, max_tokens=max_tokens, stream=True) as stream:
        assert any(choice.delta.content for event in stream for choice in event.choices)
    response = openai.responses.create(model=model, input=text, max_output_tokens=max_tokens)
    assert response.output_text
    with openai.responses.stream(model=model, input=text, max_output_tokens=max_tokens) as stream:
        assert any(event.type == "response.output_text.delta" and event.delta for event in stream)
    response = openai.completions.create(model=model, prompt="The capital of France is", max_tokens=max_tokens)
    assert response.choices[0].text
    response = anthropic.messages.create(model=model, messages=messages, max_tokens=max_tokens)
    assert any(block.type == "text" and block.text for block in response.content)
    with anthropic.messages.stream(model=model, messages=messages, max_tokens=max_tokens) as stream:
        assert any(stream.text_stream)


def main():
    from anthropic import Anthropic
    from openai import APIStatusError, NotFoundError, OpenAI

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url")
    parser.add_argument("key_file", type=Path)
    parser.add_argument("--generation", action="append", help="expected generation ID, repeat for each admitted model")
    parser.add_argument("--activation-timeout", type=int, default=600)
    parser.add_argument("--max-output-tokens", type=int, default=32)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--generation-only", action="store_true", help="require the embeddings route to return 404")
    modes.add_argument("--embedding", choices=EMBEDDING_DIMENSIONS, action="append", default=[],
                       help="also check an explicitly enabled Qwen profile; can be repeated")
    args = parser.parse_args()
    generation = args.generation or ["gemma-4-31b"]
    if len(set(generation)) != len(generation) or any(not model for model in generation) or args.activation_timeout < 0:
        parser.error("model IDs must be nonempty and unique, and activation timeout must be nonnegative")
    if args.max_output_tokens < 16:
        parser.error("SDK checks require at least 16 output tokens")
    selected = [] if args.generation_only else list(dict.fromkeys((DEFAULT_EMBEDDING, *args.embedding)))
    key = args.key_file.read_text().strip()
    base_url = args.base_url.rstrip("/")
    openai = OpenAI(base_url=base_url + "/v1", api_key=key, timeout=120, max_retries=0)
    anthropic = Anthropic(base_url=base_url, api_key=key, timeout=120, max_retries=0)
    models = sorted(item.id for item in openai.models.list())
    if models != sorted((*generation, *selected)):
        raise AssertionError(f"unexpected model list: {models}")
    text = "Answer in one word: what is the capital of France?"
    report = {"models": models, "routes_checked": 5, "sse": SSE_ROUTES, "embeddings_status": 404}
    multiple_models = len(generation) > 1
    probe_order = [*generation, generation[0]] if multiple_models else generation
    for model in probe_order:
        generation_probe(openai, anthropic, model, args.activation_timeout, APIStatusError,
                         exact_model=multiple_models, max_tokens=args.max_output_tokens)
    if multiple_models:
        report["generation_models"] = sorted(generation)
    if selected:
        report["routes_checked"] = 6
        report["embeddings_status"] = 200
        report["embeddings"] = {model: check_embedding(openai, model) for model in selected}
        rejected = sorted((set(EMBEDDING_DIMENSIONS) - set(selected)) | {UNKNOWN_EMBEDDING})
        for model in rejected:
            try:
                openai.embeddings.create(model=model, input=text)
            except APIStatusError as error:
                if error.status_code not in (400, 404):
                    raise
            else:
                raise AssertionError(f"unlisted embedding model {model} returned success")
        report["rejected_embedding_ids"] = rejected
    else:
        try:
            openai.embeddings.create(model=generation[0], input="Paris is a city.")
        except NotFoundError as error:
            assert error.code == "not_found", error
        else:
            raise AssertionError("the disabled embeddings route returned success")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
