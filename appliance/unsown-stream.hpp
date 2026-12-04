// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <arpa/inet.h>
#include <sys/socket.h>
#include <sys/time.h>

#include "usb4_socket.hpp"

namespace unsown {

inline bool required() {
    const char *mode = std::getenv("UNSOWN_RPC_TRANSPORT");
    return mode && std::strcmp(mode, "usb4") == 0;
}

inline bool peer_allowed(int fd) {
    const char *address = std::getenv("UNSOWN_RPC_ALLOWED_PEER");
    if (!address) return true;
    in_addr expected{};
    sockaddr_in peer{};
    socklen_t length = sizeof(peer);
    return inet_pton(AF_INET, address, &expected) == 1 &&
           getpeername(fd, reinterpret_cast<sockaddr *>(&peer), &length) == 0 &&
           peer.sin_family == AF_INET && peer.sin_addr.s_addr == expected.s_addr;
}

class Stream {
    static constexpr std::array<char, 8> magic = {'H', 'A', 'L', 'O', 'L', 'L', 'M', 2};
    std::unique_ptr<Usb4Socket> socket;

    static void exchange(int fd, std::array<char, 8> &header, bool write) {
        size_t offset = 0;
        while (offset < header.size()) {
            auto *data = header.data() + offset;
            const auto remaining = header.size() - offset;
            const auto count = write ? ::send(fd, data, remaining, MSG_NOSIGNAL) : ::recv(fd, data, remaining, 0);
            if (count < 0 && errno == EINTR) continue;
            if (count <= 0) throw std::runtime_error("private bootstrap socket closed or timed out");
            offset += static_cast<size_t>(count);
        }
    }

public:
    Stream(int fd, bool server) {
        const char *path = std::getenv("USB4_RDMA_SOCKET");
        if (!path || !*path) throw std::runtime_error("USB4_RDMA_SOCKET is required");

        const timeval limit{10, 0};
        if (setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &limit, sizeof(limit)) ||
            setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &limit, sizeof(limit)))
            throw std::runtime_error("could not set bootstrap deadline");

        auto header = magic;
        if (!server) exchange(fd, header, true);
        exchange(fd, header, false);
        if (header != magic) throw std::runtime_error("incompatible USB4STREAM peer");
        if (server) exchange(fd, header, true);

        socket = Usb4Socket::bootstrap(fd, server);
        if (!socket) throw std::runtime_error("could not establish USB4STREAM connection");
        ::shutdown(fd, SHUT_RDWR);
    }

    bool send(const void *data, size_t size) { return socket->send(data, size); }
    bool recv(void *data, size_t size) { return socket->receive(data, size); }
    bool recv_command(uint8_t &command) { return socket->receive_after_idle(&command); }
    bool flush() { return socket->flush(); }
};

}  // namespace unsown
