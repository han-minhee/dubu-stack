"""Initialize the private runtime state and supervise one appliance role."""
import ipaddress
import json
import os
from pathlib import Path, PurePosixPath
import re
import signal
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

import direct_server

from catalog import GIB, generation_split_gib, load_manifest, require, resident_model_bytes, select_models, stage
from router import LEMONADE_PORT, MODEL_LOAD_TIMEOUT_SECONDS

RUN = Path("/run/halo")
CACHE = Path("/var/cache/halo")


def setting(name, default=""):
    return os.getenv(name, default)


def device_capacity():
    render = Path(setting("HALO_RENDER_DEVICE", "/dev/dri/renderD128"))
    require(re.fullmatch(r"/dev/dri/renderD[0-9]+", str(render)), "invalid render device path")
    for path in [Path("/dev/kfd"), render]:
        require(path.is_char_device() and os.access(path, os.R_OK | os.W_OK),
                f"{path}: grant the container access to the host device and its numeric group")
    import resource

    require(resource.getrlimit(resource.RLIMIT_MEMLOCK)[0] == resource.RLIM_INFINITY,
            "memlock must be unlimited for the effective container user")
    name = render.name.removeprefix("renderD")
    properties = []
    for path in Path("/sys/class/kfd/kfd/topology/nodes").glob("*/properties"):
        fields = dict(line.split(maxsplit=1) for line in path.read_text().splitlines() if " " in line)
        if fields.get("drm_render_minor") == name:
            properties.append(fields)
    require(len(properties) == 1 and properties[0].get("gfx_target_version") == "110501" and
            int(properties[0].get("cwsr_size", "0")) > 0, "render device must report gfx1151 and a positive CWSR size")
    device = Path("/sys/class/drm") / render.name / "device"
    capacity = int((device / "mem_info_gtt_total").read_text()) // GIB
    total_ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // GIB
    if capacity < total_ram * 0.85:
        print(f"GTT is {capacity} GiB across {total_ram} GiB RAM. Check host TTM before large model loads.", flush=True)
    return capacity


def private_address(value):
    address = ipaddress.IPv4Address(value)
    allowed = ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "127.0.0.0/8")
    require(any(address in ipaddress.IPv4Network(network) for network in allowed),
            "bind and peer addresses must be private IPv4 or loopback")
    return str(address)


def read_peers():
    value = setting("RPC_PEERS")
    addresses = []
    if value:
        for peer in value.split(","):
            address, _, port = peer.rpartition(":")
            require(port.isascii() and port.isdigit() and 0 < int(port) < 65536, "invalid RPC peer port")
            addresses.append(f"{private_address(address)}:{int(port)}")
    require(len(addresses) <= 3 and len(set(addresses)) == len(addresses), "invalid or duplicate RPC peers")
    return addresses


def configure_gateway(allow_embeddings=False):
    key = Path(setting("API_KEY_FILE", "/run/secrets/api_key")).read_text().rstrip("\r\n")
    require(re.fullmatch(r"[A-Za-z0-9_-]{32,256}", key), "API key file must contain 32–256 URL-safe characters")
    fd = os.open(RUN / "bearer.map", os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w") as config:
        # Nginx literal map entries compare case-insensitively. A regex keeps
        # the key case-sensitive and the input alphabet excludes regex syntax.
        config.write(f'"~^Bearer {key}$" 1;\n')
    tls = setting("HALO_TLS", "1")
    require(tls in ("0", "1"), "HALO_TLS must be 0 or 1")
    listen = "listen 0.0.0.0:8000"
    if tls == "1":
        for path in ("/run/secrets/tls.crt", "/run/secrets/tls.key"):
            require(Path(path).is_file() and os.access(path, os.R_OK), f"{path}: TLS file is not readable")
        listen += " ssl;\nssl_certificate /run/secrets/tls.crt;\n"
        listen += "ssl_certificate_key /run/secrets/tls.key;\nssl_protocols TLSv1.2 TLSv1.3"
    (RUN / "listen.conf").write_text(listen + ";\n")
    route = r'"~^POST:/v1/embeddings(\?.*)?$" 1;' + "\n"
    (RUN / "embedding-route.conf").write_text(route if allow_embeddings else "")


def worker(transport):
    require(transport in ("usb4", "tcp"), "workers require an explicit cluster transport")
    bind = private_address(setting("RPC_LISTEN_IP", "127.0.0.1"))
    os.environ["HALO_RPC_ALLOWED_PEER"] = private_address(setting("HALO_RPC_ALLOWED_PEER", "127.0.0.1"))
    port = int(setting("RPC_PORT", "50052"))
    require(0 < port < 65536, "invalid worker port")
    # This image exposes one selected physical HIP GPU per host.
    executable = "/opt/halo/bin/ggml-rpc-server.bin"
    os.execv(executable, [executable, "--host", bind, "--port", str(port), "--device", "ROCm0", "-c"])


def lemond_request(endpoint, data=None, timeout=5):
    headers = {"Content-Type": "application/json"} if data is not None else {}
    body = json.dumps(data).encode() if data is not None else None
    with urlopen(Request(f"http://127.0.0.1:{LEMONADE_PORT}{endpoint}", data=body, headers=headers),
                 timeout=timeout) as response:
        return response.read(1_048_577)


def terminate(children):
    for task in children:
        if task.poll() is None:
            try:
                os.killpg(task.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + 10
    for task in children:
        try:
            task.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(task.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            task.wait()


def generation_budget(models, required_bytes, nodes, reserves):
    local_bytes = sum(required_bytes[model["id"]] for model in models
                      if model["kind"] == "embedding")
    budgets = generation_split_gib(nodes, reserves, local_bytes)
    for model in models:
        if model["kind"] == "generation":
            available = budgets[0] if model.get("placement") == "head" else sum(budgets)
            require(required_bytes[model["id"]] <= available * GIB, f"{model['id']}: profile exceeds its GTT budget")
    return budgets


def head(capacity, transport):
    peers = read_peers()
    require((not peers and transport == "local") or (peers and transport in ("usb4", "tcp")),
            "select local for a single node or select usb4/tcp and set RPC_PEERS")
    declared = setting("NODE_GIB_LIST")
    nodes = [int(value) for value in declared.split(",")] if declared else [capacity]
    require(len(nodes) == 1 + len(peers) and min(nodes) > 0 and nodes[0] <= capacity and nodes[0] >= max(nodes),
            "NODE_GIB_LIST must be head-first, use measured GTT GiB, and match peer count")
    manifest, repo, revision, token = load_manifest(len(nodes))
    manifest = select_models(manifest, setting("HALO_OPTIONAL_EMBEDDINGS"), setting("HALO_GENERATION_MODEL"),
                             setting("HALO_GENERATION_MODELS"))
    models = manifest["models"]
    generation = [model for model in models if model["kind"] == "generation"]
    embeddings = [model for model in models if model["kind"] == "embedding"]
    default_generation = manifest.get("default_generation", generation[0]["id"])
    reserves = manifest["reserve_gib"]
    # Locked bytes are a lower bound when a candidate leaves KV unspecified.
    locked_bytes = {model["id"]: resident_model_bytes(model) + (model.get("kv_bytes") or 0) for model in models}
    generation_budget(models, locked_bytes, nodes, reserves)
    catalog_root = CACHE / "models"
    layout = stage(manifest, catalog_root, repo, revision, token, setting("HALO_OFFLINE") == "1",
                   verify_mode=setting("HALO_CACHE_VERIFY_MODE", "buffered"))
    required_bytes = {model["id"]: resident_model_bytes(model) + layout[model["id"]][1]
                      for model in models}
    budgets = generation_budget(models, required_bytes, nodes, reserves)
    imported = RUN / "models"
    profiles = {}
    routes = {}
    for model in models:
        directory, _ = layout[model["id"]]
        is_generation = model["kind"] == "generation"
        model_dir = imported / ("chat" if is_generation else "embeddings") / model["id"]
        model_dir.mkdir(mode=0o700, parents=True)
        for item in model["files"]:
            name = PurePosixPath(item["path"]).name
            (model_dir / name).symlink_to(directory / name)
        artifact = directory / PurePosixPath(model["files"][0]["path"]).name
        model_peers = peers if is_generation and model.get("placement") != "head" else []
        profiles[str(artifact)] = {**model, "peers": model_peers, "split": budgets}
        routes[model["id"]] = {"kind": model["kind"], "context": model["context"]}
    print(f"Halo capacity in GiB, head first: {nodes}. Generation split: {budgets}.", flush=True)

    backend = setting("HALO_SERVER", "lemonade")
    require(backend in ("lemonade", "direct"), "HALO_SERVER must be lemonade or direct")
    (RUN / "profiles.json").write_text(json.dumps(profiles))
    route_path = RUN / "routes.json"
    route_path.write_text(json.dumps({"models": routes, "default_generation": default_generation,
                                     "backend": backend}))
    configure_gateway(allow_embeddings=bool(embeddings))
    children = []
    try:
        if backend == "direct":
            daemon = direct_server.start(RUN, profiles, len(embeddings), LEMONADE_PORT)
            children.append(daemon)
            control = direct_server.DirectControl(routes, LEMONADE_PORT)
            deadline = time.monotonic() + 45
            while True:
                try:
                    control.inventory()
                    break
                except OSError:
                    require(daemon.poll() is None and time.monotonic() < deadline, "llama-server router did not start")
                    time.sleep(0.25)
            for model in (default_generation, *(entry["id"] for entry in embeddings)):
                control.load(model)
        else:
            lemond_dir = RUN / "lemonade"
            lemond_dir.mkdir(mode=0o700, exist_ok=True)
            (lemond_dir / "config.json").write_text(json.dumps({
                "offline": True,
                "broadcast": False,
                "no_fetch_executables": True,
                "auto_check_model_updates": False,
                "auto_update_models": False,
                "inhibit_suspend": False,
                # Lemonade applies this limit separately to each model type.
                "max_loaded_models": max(1, len(embeddings)),
                "extra_models_dir": str(imported),
                "llamacpp": {"backend": "rocm", "rocm_bin": "/opt/halo/bin", "prefer_system": False},
            }))
            daemon = subprocess.Popen(["/opt/lemonade/lemond", str(lemond_dir), str(lemond_dir),
                                       "--host", "127.0.0.1", "--port", str(LEMONADE_PORT),
                                       "--log-file", "disabled", "--no-broadcast"], start_new_session=True)
            children.append(daemon)
            deadline = time.monotonic() + 45
            while True:
                try:
                    lemond_request("/live")
                    break
                except (URLError, TimeoutError):
                    require(daemon.poll() is None and time.monotonic() < deadline, "Lemonade did not start")
                    time.sleep(0.25)
            for model in (next(model for model in generation if model["id"] == default_generation), *embeddings):
                loaded = json.loads(lemond_request(
                    "/v1/load", {"model_name": model["id"], "ctx_size": model["context"]},
                    timeout=MODEL_LOAD_TIMEOUT_SECONDS))
                require(isinstance(loaded, dict) and loaded.get("status") == "success",
                        f"Lemonade did not load {model['id']}")
        children.append(subprocess.Popen([sys.executable, str(Path(__file__).with_name("router.py")), str(route_path)],
                                         start_new_session=True))
        children.append(subprocess.Popen(["nginx", "-c", "/opt/halo/nginx.conf", "-g", "daemon off;"],
                                         start_new_session=True))
        while all(task.poll() is None for task in children):
            time.sleep(0.25)
        raise RuntimeError("a supervised head process exited")
    finally:
        terminate(children)


def main():
    # A mounted scratch tmpfs may be world-writable. All runtime secret files
    # and directories created by this process are private.
    os.umask(0o077)
    require(os.getuid() != 0, "start as a non-root user with the GPU supplementary groups")
    require(RUN.is_dir() and os.access(RUN, os.W_OK), "/run/halo needs a writable tmpfs")
    for subdir in ("home", "xdg"):
        (RUN / subdir).mkdir(mode=0o700, exist_ok=True)
    transport = setting("HALO_RPC_TRANSPORT", "local")
    if transport == "usb4":
        socket = Path(setting("USB4_RDMA_SOCKET"))
        require(socket.is_socket() and os.access(socket, os.R_OK | os.W_OK), "matching usb4-rdma socket is required")
    os.environ["GGML_RPC_USB4"] = "1" if transport == "usb4" else "0"
    role = setting("NODE_ROLE", "head")
    require(role in ("head", "worker"), "NODE_ROLE must be head or worker")
    capacity = device_capacity()
    if role == "worker":
        worker(transport)
    else:
        head(capacity, transport)


def stop(_signal, _frame):
    raise SystemExit(0)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        main()
    except (ValueError, OSError, RuntimeError, KeyError, TypeError) as exc:
        print(f"halo-llm startup failed: {exc}", file=sys.stderr)
        sys.exit(1)
