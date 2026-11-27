"""Wire Halo's pinned USB4 transport into GGML RPC."""
from pathlib import Path
import sys

root = Path(sys.argv[1]) / "ggml/src/ggml-rpc"
cpp = root / "transport.cpp"
source = cpp.read_text()


def replace(text, old, new):
    if text.count(old) != 1:
        raise SystemExit(f"RPC patch context changed: {old}")
    return text.replace(old, new)


def insert(old, new):
    global source
    source = replace(source, old, new)


insert('#include "transport.h"', '#include "transport.h"\n#include "halo-stream.hpp"')
insert("struct socket_t::impl {", "struct socket_t::impl {\n    std::unique_ptr<halo::Stream> halo_stream;\n    bool halo_failed = false;")
for operation, pointer in (("send", "const void *"), ("recv", "void *")):
    marker = f"bool socket_t::impl::{operation}_data({pointer} data, size_t size) {{"
    insert(marker, marker + f"\n    if (halo_failed) return false;\n    if (halo_stream) return halo_stream->{operation}(data, size);")
insert("bool socket_t::impl::flush() {", """bool socket_t::impl::flush() {
    if (halo_failed) return false;
    if (halo_stream) return halo_stream->flush();""")
insert("bool socket_t::flush() {", """bool socket_t::recv_command(uint8_t &command) {
    if (pimpl->halo_stream) return pimpl->halo_stream->recv_command(command);
    return recv_data(&command, sizeof(command));
}

bool socket_t::flush() {""")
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

header = root / "transport.h"
declaration = "    bool recv_data(void * data, size_t size);"
header_source = replace(header.read_text(), declaration, declaration + "\n    bool recv_command(uint8_t &command);")

# Preserve unbounded idle only at a normal worker command boundary. The HELLO
# exchange, request bodies, and client responses keep their transfer deadline.
rpc = root / "ggml-rpc.cpp"
command = "    while (true) {\n        if (!sock->recv_data(&cmd, 1)) {"
rpc_source = replace(rpc.read_text(), command, "    while (true) {\n        if (!sock->recv_command(cmd)) {")

cpp.write_text(source)
header.write_text(header_source)
rpc.write_text(rpc_source)
cmake = root / "CMakeLists.txt"
with cmake.open("a") as output:
    output.write("""
target_include_directories(ggml-rpc PRIVATE /src/halo /opt/usb4/include)
target_link_directories(ggml-rpc PRIVATE /opt/usb4/lib)
target_link_libraries(ggml-rpc PRIVATE usb4_rpc)
""")
