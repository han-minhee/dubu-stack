"""Client contract for one supervised, host-local Qwen NF4 profile.

On Linux, the caller must claim the supervisor before it starts any native
generation process. It owns the session through native shutdown. Closing the
persistent control socket revokes the private data bearer key and requires the
supervisor to reap the engine before acknowledging another claim.

The fixed control.sock accepts one JSON line at a time. Each request has
version, action and model. Claim additionally carries a fresh data key.
Replies contain version, model, identity and state. Idle means the supervisor
has verified that its generation process tree is gone. Ready requires the
pinned engine to pass readiness and report the exact configured model ID.
An ambiguous process state must never be acknowledged as idle. A transport or
protocol failure invalidates this head's session.

The fixed inference.sock accepts HTTP for the four generation routes and
authenticates the private bearer token. Public credentials end at the gateway.
No model can choose a command, path, socket or transport through its API body.
This seam has no entrypoint configuration until a supervisor is qualified.
"""

from contextlib import closing
import http.client
import json
import os
from pathlib import Path
import secrets
import socket
import stat
import struct
from threading import Lock
import time


MODEL = "qwen3.8-27b-nf4"
CONTEXT = 8192
IDENTITY = {
    "image": "sha256:bfd8e09e5b15b83a7a0c902539d9d47c2f29f13667a5aec7ab59874eae85d6e0",
    "weights": "8aa5f05d26b7205477066e1449e0af13f762a299",
    "weights_lock": "31bcd1f6347e188265fa825db241b269b0fa501e871cd00b24fbecf31536a53b",
    "sdk_wheel": "ec6661c57b2dcc47414a767e6e3335c7ed3d19c9696999283a3c82e95c756a3c",
}
CONTROL_BYTES = 4096
CONTROL_ERRORS = (OSError, RuntimeError, ValueError, http.client.HTTPException)
COMMON = {"model", "temperature", "stream"}
CHAT = "/v1/chat/completions"
COMPLETIONS = "/v1/completions"
RESPONSES = "/v1/responses"
MESSAGES = "/v1/messages"
ROUTE_FIELDS = {
    CHAT: COMMON | {"messages", "max_tokens", "max_completion_tokens", "stream_options"},
    COMPLETIONS: COMMON | {"prompt", "max_tokens", "stream_options"},
    RESPONSES: COMMON | {"input", "instructions", "max_output_tokens", "store"},
    MESSAGES: {"model", "messages", "system", "max_tokens", "stream"},
}


def unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("NF4 control reply contains duplicate fields")
    return fields


def text(value):
    return isinstance(value, str) and bool(value.strip())


def text_message(message, roles, blocks):
    if not isinstance(message, dict) or message.keys() != {"role", "content"}:
        return False
    if not isinstance(message["role"], str) or message["role"] not in roles:
        return False
    content = message["content"]
    return text(content) or (
        blocks and isinstance(content, list) and bool(content)
        and all(isinstance(block, dict) and block.keys() == {"type", "text"}
                and block["type"] == "text" and text(block["text"]) for block in content)
    )


def stateless_body(route, document):
    """Allow only the verified text request shape and disable Responses storage."""
    fields = ROUTE_FIELDS.get(route)
    if fields is None or document.keys() - fields or document.get("model") != MODEL:
        raise ValueError("Use a supported stateless text request for this model")
    if "stream" in document and type(document["stream"]) is not bool:
        raise ValueError("Stream must be a boolean")
    if "temperature" in document:
        value = document["temperature"]
        if type(value) not in (int, float) or not 0 <= value <= 2:
            raise ValueError("Temperature must be between 0 and 2")
    for name, minimum in (("max_tokens", 1), ("max_completion_tokens", 1), ("max_output_tokens", 16)):
        if name in document and (type(document[name]) is not int or not minimum <= document[name] <= CONTEXT):
            raise ValueError("The requested output limit is outside this model's bounds")
    if "max_tokens" in document and "max_completion_tokens" in document:
        raise ValueError("Set one output token limit")
    if "stream_options" in document:
        options = document["stream_options"]
        if (document.get("stream") is not True or not isinstance(options, dict)
                or options.keys() - {"include_usage"}
                or any(type(value) is not bool for value in options.values())):
            raise ValueError("Only streaming usage options are supported")
    if route in (CHAT, MESSAGES):
        messages = document.get("messages")
        roles = ("user", "assistant") if route == MESSAGES else ("system", "user", "assistant")
        if not isinstance(messages, list) or not messages or not all(
                text_message(message, roles, route == MESSAGES) for message in messages):
            raise ValueError("Messages must contain text and a supported role")
    if route == CHAT and not any(message["role"] == "user" for message in document["messages"]):
        raise ValueError("Chat must include a user message")
    if route == MESSAGES and ("max_tokens" not in document or
                              ("system" in document and not text(document["system"]))):
        raise ValueError("Messages requires max_tokens and text system instructions")
    if route == COMPLETIONS and not text(document.get("prompt")):
        raise ValueError("Completions requires a text prompt")
    if route == RESPONSES:
        if (not text(document.get("input")) or document.get("store", False) is not False
                or ("instructions" in document and not text(document["instructions"]))):
            raise ValueError("Responses requires text input and store=false")
        document = {**document, "store": False}
    return json.dumps(document, separators=(",", ":"), ensure_ascii=True).encode()


def private_mode(path, kind):
    info = path.lstat()
    if not kind(info.st_mode) or info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) & 0o077:
        raise RuntimeError("NF4 socket path must be private and owned by the head UID")


def connect(directory, name, timeout):
    if not hasattr(socket, "SO_PEERCRED"):
        raise RuntimeError("NF4 private sockets require Linux peer credentials")
    private_mode(directory, stat.S_ISDIR)
    path = directory / name
    private_mode(path, stat.S_ISSOCK)
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        client.settimeout(timeout)
        client.connect(str(path))
        size = struct.calcsize("3i")
        _, uid, _ = struct.unpack("3i", client.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, size))
        if uid != os.geteuid():
            raise RuntimeError("NF4 supervisor peer UID does not match the head")
        return client
    except CONTROL_ERRORS:
        client.close()
        raise


class UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, directory):
        super().__init__("localhost", timeout=115)
        self.directory = directory

    def connect(self):
        self.sock = connect(self.directory, "inference.sock", self.timeout)


class Nf4Session:
    """Hold an exclusive supervisor fence until this socket closes."""

    def __init__(self, directory):
        self.directory = Path(directory)
        if not self.directory.is_absolute():
            raise ValueError("NF4 supervisor socket directory must be absolute")
        self.key = secrets.token_urlsafe(32)
        self.lock = Lock()
        self.socket = connect(self.directory, "control.sock", 5)
        try:
            if self.command("claim", 15, self.key) != "idle":
                raise RuntimeError("NF4 did not confirm an empty generation slot")
        except CONTROL_ERRORS:
            self.close()
            raise

    def close(self):
        # Do not wait for an in-progress command when the owner is exiting.
        with closing(self.socket):
            try:
                self.socket.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def command(self, action, timeout, key=None):
        request = {"version": 1, "action": action, "model": MODEL}
        if key is not None:
            request["key"] = key
        deadline = time.monotonic() + timeout
        if not self.lock.acquire(timeout=timeout):
            raise TimeoutError("NF4 control session is busy")
        try:
            self.socket.settimeout(max(0.000001, deadline - time.monotonic()))
            self.socket.sendall(json.dumps(request, separators=(",", ":")).encode() + b"\n")
            raw = bytearray()
            while b"\n" not in raw:
                self.socket.settimeout(max(0.000001, deadline - time.monotonic()))
                data = self.socket.recv(CONTROL_BYTES + 1 - len(raw))
                if not data or len(raw) + len(data) > CONTROL_BYTES:
                    raise RuntimeError("NF4 control reply was incomplete or too large")
                raw.extend(data)
            if (time.monotonic() > deadline or raw[-1:] != b"\n" or raw.count(b"\n") != 1):
                raise RuntimeError("NF4 control reply violated its framing")
            reply = json.loads(raw, object_pairs_hook=unique_fields)
            if (not isinstance(reply, dict) or reply.keys() != {"version", "model", "identity", "state"}
                    or type(reply["version"]) is not int or reply["version"] != 1 or reply["model"] != MODEL
                    or reply["identity"] != IDENTITY or reply["state"] not in ("idle", "ready")):
                raise RuntimeError("NF4 control reply did not match the pinned profile")
            return reply["state"]
        except CONTROL_ERRORS:
            self.close()
            raise
        finally:
            self.lock.release()

    def status(self):
        return self.command("status", 5)

    def load(self):
        if self.command("start", 600) != "ready":
            raise RuntimeError("NF4 startup did not reach readiness")

    def unload(self):
        if self.command("stop", 45) != "idle":
            raise RuntimeError("NF4 did not release the generation slot")

    def upstream(self):
        return UnixHTTPConnection(self.directory), {"Authorization": "Bearer " + self.key}


class MixedGeneration:
    """Run native and NF4 transitions through a single generation slot."""

    model = MODEL
    request_body = staticmethod(stateless_body)

    def __init__(self, native, nf4, default):
        self.native = native
        self.nf4 = nf4
        self.native_transition_uncertain = False
        if default not in native.models or self.current() != default:
            raise RuntimeError("Head startup did not observe its single native default")

    def require_known_native_state(self):
        if self.native_transition_uncertain:
            raise RuntimeError("Native generation must be stopped before recovering ownership")

    def current(self):
        self.require_known_native_state()
        native = self.native.loaded()
        nf4 = self.nf4.status() == "ready"
        if not native.issubset(self.native.models) or len(native) + nf4 > 1:
            raise RuntimeError("Unexpected resident generation engines")
        return MODEL if nf4 else next(iter(native), None)

    def load(self, model):
        if model == MODEL:
            self.nf4.load()
        else:
            self.transition_native(self.native.load, model)

    def unload(self, model):
        if model == MODEL:
            self.nf4.unload()
        else:
            self.transition_native(self.native.unload, model)

    def transition_native(self, transition, model):
        try:
            transition(model)
        except CONTROL_ERRORS:
            # Inventory may still appear empty while a failed control call is
            # being handled. Keep both generation engines fenced until restart.
            self.native_transition_uncertain = True
            raise

    def switch(self, previous, target):
        current = self.current()
        if previous is not None and current not in (previous, None):
            raise RuntimeError("Resident generation model differs from the router slot")
        if current == target:
            return target
        try:
            if current is not None:
                self.unload(current)
            if self.current() is not None:
                raise RuntimeError("Previous engine still occupies the generation slot")
            self.load(target)
            if self.current() == target:
                return target
        except CONTROL_ERRORS:
            pass
        # Recovery is allowed only after both controllers confirm ownership.
        observed = self.current()
        if observed == target:
            self.unload(target)
            observed = self.current()
        rollback = previous if previous is not None else current
        if observed is None and rollback is not None:
            self.load(rollback)
            observed = self.current()
        return rollback if observed == rollback else None

    def upstream(self, model):
        self.require_known_native_state()
        if self.nf4.status() != ("ready" if model == MODEL else "idle"):
            raise RuntimeError("NF4 supervisor state differs from the router slot")
        return self.nf4.upstream() if model == MODEL else (None, {})
