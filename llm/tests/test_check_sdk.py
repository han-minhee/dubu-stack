"""Exercise the release SDK checker against local SDK HTTP transports."""

import io
import json
from pathlib import Path
import sys
import tempfile
from threading import Barrier
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bin"))
from dubu_llm.evidence.check_sdk import (DEFAULT_EMBEDDING, SSE_ROUTES, check_concurrent_retrieval, completions_stream,
                       embeddings, generation_probe, main)
from dubu_llm.evidence.verify_release import verify_sdk

try:
    import anthropic
    from anthropic import _base_client as anthropic_transport
    import openai
    try:
        import httpx
    except ImportError:
        import httpx2 as httpx
except ImportError:
    anthropic = httpx = openai = None


MODEL = "fixture-model"
KEY = "fixture-api-key"
ALIAS = "incorrect-model"
USAGE = {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}


class ReceiptTests(unittest.TestCase):
    def test_old_release_receipts_keep_their_sse_contract(self):
        verify_sdk({"routes_checked": 5, "embeddings_status": 404,
                    "sse": ["chat/completions", "responses", "messages"]}, [])
        self.assertEqual(SSE_ROUTES, ["chat/completions", "responses", "messages"])


class ConcurrentRetrievalTests(unittest.TestCase):
    def check_replies(self, reply, requests=4):
        arrived = Barrier(requests, timeout=5)

        def create(*, model, messages, max_tokens, temperature):
            self.assertEqual((model, max_tokens, temperature), (MODEL, 32, 0))
            code = messages[0]["content"].rsplit(": ", 1)[1].removesuffix(".")
            arrived.wait()
            message = SimpleNamespace(content=reply(code))
            return SimpleNamespace(model=model, choices=[SimpleNamespace(message=message)])

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        check_concurrent_retrieval(client, MODEL, requests, 32)

    def test_accepts_each_request_own_code(self):
        for requests in (2, 4):
            with self.subTest(requests=requests):
                self.check_replies(lambda code: f"`{code}`", requests)

    def test_rejects_peer_code_even_when_own_code_is_present(self):
        with self.assertRaisesRegex(AssertionError, "another request's code"):
            self.check_replies(lambda code: f"{code} UMA-721002")

    def test_rejects_partial_code_match(self):
        with self.assertRaisesRegex(AssertionError, "missed its code"):
            self.check_replies(lambda code: f"{code}0")


@unittest.skipIf(openai is None, "requires the OpenAI, Anthropic and httpx packages")
class SdkWireTests(unittest.TestCase):
    def setUp(self):
        self.failure = None
        self.wrong_model = None
        self.embedding_reply = None
        self.records = []
        self.oai = self.make_openai()
        self.claude = self.make_anthropic()

    def make_openai(self, **kwargs):
        options = {"base_url": "http://fixture.invalid/v1", "api_key": KEY, "max_retries": 0, **kwargs}
        client = openai.OpenAI(**options, http_client=httpx.Client(transport=httpx.MockTransport(self.dispatch)))
        self.addCleanup(client.close)
        return client

    def make_anthropic(self, **kwargs):
        options = {"base_url": "http://fixture.invalid", "auth_token": KEY, "max_retries": 0, **kwargs}
        # Anthropic 2.x uses httpx2 while older versions use httpx.
        transport = getattr(anthropic_transport, "httpx2", getattr(anthropic_transport, "httpx", httpx))

        def dispatch(request):
            response = self.dispatch(request)
            return transport.Response(response.status_code, headers=response.headers.multi_items(),
                                      content=response.content)

        client = anthropic.Anthropic(**options, http_client=transport.Client(transport=transport.MockTransport(dispatch)))
        self.addCleanup(client.close)
        return client

    def dispatch(self, request):
        self.assertEqual(request.headers.get("Authorization"), "Bearer " + KEY)
        path = request.url.path
        if path == "/v1/models":
            return httpx.Response(200, json={"object": "list", "data": [
                {"id": MODEL, "object": "model", "created": 0, "owned_by": "fixture"},
            ]})
        if path == "/v1/embeddings":
            if self.embedding_reply is None:
                return httpx.Response(404, json={"error": {"message": "Not found", "code": "not_found"}})
            self.assertEqual(json.loads(request.content)["model"], DEFAULT_EMBEDDING)
            return httpx.Response(200, json={"object": "list", "model": self.embedding_reply,
                "data": [{"object": "embedding", "index": 0, "embedding": [1.0] + [0.0] * 1023}],
                "usage": {"prompt_tokens": 5, "total_tokens": 5}})
        body = json.loads(request.content)
        self.assertEqual(body["model"], MODEL)
        route = path.removeprefix("/v1/")
        streaming = body.get("stream", False)
        self.records.append((route, streaming))

        def id_for(stage):
            return ALIAS if self.wrong_model == (route, stage) else MODEL

        if route == "chat/completions":
            base = {"id": "chat-1", "model": id_for("response"), "created": 1}
            if not streaming:
                return httpx.Response(200, json={**base, "object": "chat.completion", "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "Paris"}, "finish_reason": "stop"},
                ]})
            frames = [
                {**base, "model": id_for(stage), "object": "chat.completion.chunk", "choices": [
                    {"index": 0, "delta": {"content": text}, "finish_reason": finish},
                ]}
                for stage, text, finish in (("first", "Paris", None), ("terminal", "", "stop"))
            ]
            return self.sse(frames + ["[DONE]"])

        if route == "completions":
            base = {"id": "cmpl-1", "model": id_for("response"), "created": 1, "object": "text_completion"}
            choice = {"index": 0, "text": " Paris", "logprobs": None, "finish_reason": "stop"}
            if not streaming:
                return httpx.Response(200, json={**base, "choices": [choice]})
            self.assertEqual(body["stream_options"], {"include_usage": True})
            frames = [
                {**base, "model": id_for("first"), "choices": [{**choice, "finish_reason": None}]},
                {**base, "model": id_for("terminal"), "choices": [
                    {**choice, "text": "", "finish_reason": "unknown" if self.failure == "finish" else "stop"},
                ]},
            ]
            if self.failure != "usage":
                frames.append({**base, "model": id_for("usage"), "choices": [], "usage": USAGE})
            if self.failure != "done":
                frames.append("[DONE]")
            return self.sse(frames, content_type="application/json" if self.failure == "mime" else "text/event-stream")

        if route == "responses":
            content = {"type": "output_text", "text": "Paris", "annotations": []}
            item = {"type": "message", "id": "msg-1", "role": "assistant", "status": "completed", "content": [content]}
            response = {"id": "resp-1", "model": id_for("response"), "object": "response", "created_at": 1,
                        "status": "completed", "output": [item], "tools": [], "tool_choice": "auto",
                        "parallel_tool_calls": False, "text": None}
            if not streaming:
                return httpx.Response(200, json=response)
            created = {"id": response["id"], "object": "response", "status": "in_progress"}
            if id_for("first") != MODEL:
                created["model"] = id_for("first")
            frames = [
                {"type": "response.created", "sequence_number": 0, "response": created},
                {"type": "response.in_progress", "sequence_number": 1, "response": created},
                {"type": "response.output_item.added", "sequence_number": 2, "output_index": 0,
                 "item": {**item, "status": "in_progress", "content": []}},
                {"type": "response.content_part.added", "sequence_number": 3, "item_id": "msg-1",
                 "output_index": 0, "content_index": 0, "part": {**content, "text": ""}},
                {"type": "response.output_text.delta", "sequence_number": 4, "item_id": "msg-1",
                 "output_index": 0, "content_index": 0, "delta": "Paris", "logprobs": []},
                {"type": "response.completed", "sequence_number": 5, "response": {
                    **response, "model": id_for("terminal"),
                }},
            ]
            return self.sse(frames)

        self.assertEqual(route, "messages")
        usage = {"input_tokens": 5, "output_tokens": 1}
        content = {"type": "text", "text": "Paris"}
        message = {"id": "msg-1", "role": "assistant", "type": "message", "model": id_for("response"),
                   "content": [content], "stop_reason": "end_turn", "stop_sequence": None, "usage": usage}
        if not streaming:
            return httpx.Response(200, json=message)
        frames = [
            {"type": "message_start", "message": {**message, "model": id_for("first"), "content": []}},
            {"type": "content_block_start", "index": 0, "content_block": {**content, "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Paris"}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
             "usage": {"output_tokens": 1}},
            {"type": "message_stop"},
        ]
        return self.sse(frames, named=True)

    @staticmethod
    def sse(frames, *, named=False, content_type="text/event-stream"):
        body = ""
        for event in frames:
            if named:
                body += "event: " + event["type"] + "\r\n"
            body += "data: " + (event if isinstance(event, str) else json.dumps(event)) + "\r\n\r\n"
        return httpx.Response(200, content=body.encode(), headers={"Content-Type": content_type})

    def probe(self):
        return generation_probe(self.oai, self.claude, MODEL, 0, openai.APIStatusError, max_tokens=32)

    def cli_receipt(self, *flags):
        with tempfile.TemporaryDirectory() as folder:
            key = Path(folder) / "api-key"
            key.write_text(KEY + "\n")
            args = ["check_sdk", "http://fixture.invalid", str(key), "--generation", MODEL, "--generation-only", *flags]
            with patch.object(openai, "OpenAI", return_value=self.oai), \
                    patch.object(anthropic, "Anthropic", return_value=self.claude) as factory, \
                    patch.object(sys, "argv", args), patch("sys.stdout", new_callable=io.StringIO) as output:
                main()
            self.assertEqual(factory.call_args.kwargs["auth_token"], KEY)
        return json.loads(output.getvalue())

    def test_cli_adds_verified_legacy_completion_without_changing_release_shape(self):
        receipt = self.cli_receipt()
        verify_sdk(receipt, [], MODEL)
        self.assertNotIn("concurrent_retrieval", receipt)
        self.assertEqual(receipt["legacy_completions_sse"][MODEL], {
            "done": True, "finish_reason": "stop", "usage": {"prompt_tokens": 5, "completion_tokens": 1},
        })
        self.assertEqual(
            self.records, [(route, stream) for route in ("chat/completions", "responses", "completions", "messages")
                           for stream in (False, True)],
        )

    def test_cli_records_optional_concurrent_retrieval(self):
        with patch("check_sdk.check_concurrent_retrieval") as probe:
            receipt = self.cli_receipt("--concurrent-retrieval", "4")
        probe.assert_called_once_with(self.oai, MODEL, 4, 32)
        self.assertEqual(receipt["concurrent_retrieval"], {MODEL: {"requests": 4}})
        verify_sdk(receipt, [], MODEL)

    def test_legacy_completion_rejects_bad_wire_termination_usage_and_mime(self):
        for failure, message in (("done", r"\[DONE\]"), ("usage", "positive prompt"),
                                 ("mime", "SSE content type"), ("finish", "invalid stream finish reason")):
            with self.subTest(failure=failure):
                self.failure = failure
                with self.assertRaisesRegex(AssertionError, message):
                    completions_stream(self.oai, MODEL, "The capital is", 32)

    def test_rejects_mismatched_model_ids_in_all_generation_results(self):
        for route, stages in (("chat/completions", ("response", "terminal")),
                              ("responses", ("response", "terminal")),
                              ("completions", ("response", "usage")),
                              ("messages", ("response", "first"))):
            for stage in stages:
                with self.subTest(route=route, stage=stage):
                    self.wrong_model = route, stage
                    with self.assertRaisesRegex(AssertionError, f"/v1/{route}: expected model"):
                        self.probe()

    def test_embedding_client_requires_the_advertised_embedding_model(self):
        self.embedding_reply = DEFAULT_EMBEDDING
        self.assertEqual(len(embeddings(self.oai, DEFAULT_EMBEDDING, "test", exact_model=True)[0]), 1024)
        self.embedding_reply = ALIAS
        with self.assertRaisesRegex(AssertionError, "/v1/embeddings: expected model"):
            embeddings(self.oai, DEFAULT_EMBEDDING, "test", exact_model=True)
