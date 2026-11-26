"""Add HALO's listener and stream to the pinned GGML RPC socket implementation."""
from pathlib import Path
import sys

root = Path(sys.argv[1]) / "ggml/src/ggml-rpc"
cpp = root / "transport.cpp"
source = cpp.read_text()


def insert(old, new):
    global source
    if source.count(old) != 1:
        raise SystemExit(f"RPC patch context changed: {old}")
    source = source.replace(old, new)


insert('#include "transport.h"', '#include "transport.h"\n#include "halo-stream.hpp"')
insert("struct socket_t::impl {", "struct socket_t::impl {\n    std::unique_ptr<halo::Stream> halo_stream;\n    bool halo_failed = false;")
for operation, pointer in (("send", "const void *"), ("recv", "void *")):
    marker = f"bool socket_t::impl::{operation}_data({pointer} data, size_t size) {{"
    insert(marker, marker + f"\n    if (halo_failed) return false;\n    if (halo_stream) return halo_stream->{operation}(data, size);")
insert('    return pimpl->use_rdma ? "RDMA" : "TCP";',
       '    if (pimpl->halo_stream) return "usb4-rdma USB4STREAM (host staging)";\n'
       '    return pimpl->use_rdma ? "RDMA" : "TCP";')
for role, fd in (("true", "client_socket_fd"), ("false", "sockfd")):
    marker = f"    return socket_ptr(new socket_t(std::make_unique<impl>({fd})));"
    if role == "false":
        marker = '    LOG_DBG("[%s] connected to %s:%d\\n", __func__, host, port);\n' + marker
    peer_check = """
    if (!halo::peer_allowed(client_socket_fd)) {
        peer->halo_failed = true;
        shutdown(peer->fd, SHUT_RDWR);
        return socket_ptr(new socket_t(std::move(peer)));
    }""" if role == "true" else ""
    on_failure = "peer->halo_failed = true;" if role == "true" else "return nullptr;"
    insert(marker, f"""    auto peer = std::make_unique<impl>({fd});{peer_check}
    if (halo::required()) {{
        try {{
            peer->halo_stream = std::make_unique<halo::Stream>({fd}, {role});
            close({fd});
            peer->fd = -1;
        }} catch (const std::exception &error) {{
            LOG_ERROR("USB4STREAM bootstrap failed: %s\\n", error.what());
            shutdown(peer->fd, SHUT_RDWR);
            {on_failure}
        }}
    }}
    return socket_ptr(new socket_t(std::move(peer)));""")
cpp.write_text(source)
cmake = root / "CMakeLists.txt"
with cmake.open("a") as output:
    output.write("""
target_include_directories(ggml-rpc PRIVATE /src/halo /opt/usb4/include)
target_link_directories(ggml-rpc PRIVATE /opt/usb4/lib)
target_link_libraries(ggml-rpc PRIVATE usb4_rdma)
""")
