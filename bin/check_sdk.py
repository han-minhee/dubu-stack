#!/usr/bin/env python3
"""Verify the selected Unsown profiles through the OpenAI and Anthropic SDKs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import re
from threading import Barrier
import time


DEFAULT_EMBEDDING = "qwen3-embedding-0.6b"
EMBEDDING_DIMENSIONS = {DEFAULT_EMBEDDING: 1024, "qwen3-embedding-4b": 2560, "qwen3-embedding-8b": 4096}
UNKNOWN_EMBEDDING = "unlisted-unsown-embedding"
# Keep the release collector's existing SSE field stable.
SSE_ROUTES = ["chat/completions", "responses", "messages"]


def check_model(observed, expected, route):
    if observed != expected:
        raise AssertionError(f"/v1/{route}: expected model {expected!r}, received {observed!r}")


def check_concurrent_retrieval(client, model, requests, max_tokens):
    codes = [f"UNSOWN-{721001 + index}" for index in range(requests)]
    start = Barrier(requests, timeout=10)

    def retrieve(index):
        prompt = f"Read this record and return its verification code only. Verification code: {codes[index]}."
        start.wait()
        return client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens, temperature=0,
        )

    with ThreadPoolExecutor(max_workers=requests) as pool:
        for index, response in enumerate(pool.map(retrieve, range(requests))):
            check_model(response.model, model, "chat/completions")
            label = f"{model}: concurrent retrieval request {index + 1}"
            if len(response.choices) != 1:
                raise AssertionError(f"{label} did not return one completion")
            content = response.choices[0].message.content or ""
            returned = set(re.findall(r"\bUNSOWN-[0-9]{6}\b", content))
            code = codes[index]
            if returned.intersection(codes) - {code}:
                raise AssertionError(f"{label} returned another request's code")
            if code not in returned:
                raise AssertionError(f"{label} missed its code")


def embeddings(client, model, inputs, *, exact_model=False):
    expected_width = EMBEDDING_DIMENSIONS[model]
    result = client.embeddings.create(model=model, input=inputs, encoding_format="float")
    if exact_model:
        check_model(result.model, model, "embeddings")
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


def check_embedding(client, model, *, exact_model=False):
    first = "A penguin swims below the ice."
    second = "A compiler checks the syntax of a program."
    one, = embeddings(client, model, first, exact_model=exact_model)
    two, = embeddings(client, model, second, exact_model=exact_model)
    batch = embeddings(client, model, [second, first], exact_model=exact_model)
    tolerance = 0.05
    if math.dist(one, two) <= tolerance or any(
        math.dist(expected, observed) > tolerance for expected, observed in zip((two, one), batch)
    ):
        raise AssertionError(f"{model}: reversed batch does not preserve distinct single-input embeddings")
    return {"dimensions": EMBEDDING_DIMENSIONS[model], "unit_norm": True, "batch_order": True}


def completions_stream(client, model, prompt, max_tokens):
    from openai.types import Completion

    visible = done = False
    finish_reason = None
    usage = None
    data_lines = []
    # The SDK's normal Stream iterator consumes [DONE] internally. Its raw
    # response wrapper lets us verify framing and parse each Completion once.
    with client.completions.with_streaming_response.create(
        model=model, prompt=prompt, max_tokens=max_tokens, stream=True,
        stream_options={"include_usage": True},
    ) as response:
        content_type = response.headers.get("Content-Type", "").partition(";")[0].strip().lower()
        if content_type != "text/event-stream":
            raise AssertionError("/v1/completions: expected an SSE content type")
        for line in response.iter_lines():
            if line.startswith("data:"):
                data_lines.append(line[5:].removeprefix(" "))
            if line or not data_lines:
                continue
            data = "\n".join(data_lines)
            data_lines.clear()
            if data == "[DONE]":
                done = True
                break
            payload = json.loads(data)
            if not isinstance(payload, dict) or payload.get("error") is not None:
                raise AssertionError("/v1/completions: stream reported an error")
            # Legacy delta choices have a null finish_reason until the terminal
            # chunk. Match the SDK stream's permissive model construction.
            event = Completion.construct(**payload)
            check_model(event.model, model, "completions")
            for choice in event.choices:
                visible |= isinstance(choice.text, str) and bool(choice.text.strip())
                if choice.finish_reason is not None:
                    if choice.finish_reason not in ("stop", "length", "content_filter"):
                        raise AssertionError("/v1/completions: invalid stream finish reason")
                    finish_reason = choice.finish_reason
            if event.usage is not None:
                usage = event.usage
    if not done or not visible or not finish_reason:
        raise AssertionError("/v1/completions: stream requires visible text, finish reason, and [DONE]")
    counters = {name: getattr(usage, name, None) for name in ("prompt_tokens", "completion_tokens")}
    if any(type(value) is not int or value <= 0 for value in counters.values()):
        raise AssertionError("/v1/completions: stream requires positive prompt and completion token counts")
    return {"done": True, "finish_reason": finish_reason, "usage": counters}


def generation_probe(openai, anthropic, model, activation_timeout, status_error, *, max_tokens):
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
    check_model(response.model, model, "chat/completions")
    assert response.choices[0].message.content
    with openai.chat.completions.create(model=model, messages=messages, max_tokens=max_tokens, stream=True) as stream:
        visible = False
        for event in stream:
            check_model(event.model, model, "chat/completions")
            visible |= any(choice.delta.content for choice in event.choices)
        assert visible

    response = openai.responses.create(model=model, input=text, max_output_tokens=max_tokens)
    check_model(response.model, model, "responses")
    assert response.output_text
    with openai.responses.stream(model=model, input=text, max_output_tokens=max_tokens) as stream:
        visible = False
        for event in stream:
            nested = getattr(event, "response", None)
            if nested is not None:
                # Native startup frames carry only an ID and status.
                if nested.model is not None or event.type not in ("response.created", "response.in_progress"):
                    check_model(nested.model, model, "responses")
            visible |= event.type == "response.output_text.delta" and bool(event.delta)
        check_model(stream.get_final_response().model, model, "responses")
        assert visible

    prompt = "The capital of France is"
    response = openai.completions.create(model=model, prompt=prompt, max_tokens=max_tokens)
    check_model(response.model, model, "completions")
    assert response.choices[0].text
    legacy_sse = completions_stream(openai, model, prompt, max_tokens)

    response = anthropic.messages.create(model=model, messages=messages, max_tokens=max_tokens)
    check_model(response.model, model, "messages")
    assert any(block.type == "text" and block.text for block in response.content)
    with anthropic.messages.stream(model=model, messages=messages, max_tokens=max_tokens) as stream:
        visible = False
        for event in stream:
            if event.type == "message_start":
                check_model(event.message.model, model, "messages")
            if event.type == "content_block_delta" and event.delta.type == "text_delta":
                visible |= bool(event.delta.text)
        check_model(stream.get_final_message().model, model, "messages")
        assert visible
    return legacy_sse


def main():
    from anthropic import Anthropic
    from openai import APIStatusError, NotFoundError, OpenAI

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url")
    parser.add_argument("key_file", type=Path)
    parser.add_argument("--generation", action="append", help="expected generation ID, repeat for each admitted model")
    parser.add_argument("--activation-timeout", type=int, default=1100,
                        help="503 retry budget in seconds per model (default: 1100)")
    parser.add_argument("--max-output-tokens", type=int, default=32)
    parser.add_argument("--concurrent-retrieval", type=int, choices=(2, 4),
                        help="check that concurrent chat requests each return their own verification code")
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
    anthropic = Anthropic(base_url=base_url, auth_token=key, timeout=120, max_retries=0)
    models = sorted(item.id for item in openai.models.list())
    if models != sorted((*generation, *selected)):
        raise AssertionError(f"unexpected model list: {models}")
    text = "Answer in one word: what is the capital of France?"
    report = {"models": models, "routes_checked": 5, "sse": SSE_ROUTES, "embeddings_status": 404}
    multiple_models = len(generation) > 1
    probe_order = [*generation, generation[0]] if multiple_models else generation
    report["legacy_completions_sse"] = {}
    if args.concurrent_retrieval:
        report["concurrent_retrieval"] = {}
    for model in probe_order:
        report["legacy_completions_sse"][model] = generation_probe(
            openai, anthropic, model, args.activation_timeout, APIStatusError, max_tokens=args.max_output_tokens,
        )
        if args.concurrent_retrieval:
            check_concurrent_retrieval(openai, model, args.concurrent_retrieval, args.max_output_tokens)
            report["concurrent_retrieval"][model] = {"requests": args.concurrent_retrieval}
    if multiple_models:
        report["generation_models"] = sorted(generation)
    if selected:
        report["routes_checked"] = 6
        report["embeddings_status"] = 200
        report["embeddings"] = {model: check_embedding(openai, model, exact_model=True) for model in selected}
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
