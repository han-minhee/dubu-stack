// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <thread>
#include <arpa/inet.h>
#include <sys/socket.h>
#include <usb4_rdma.h>

namespace halo {

inline bool required() {
    const char *mode = std::getenv("HALO_RPC_TRANSPORT");
    return mode && std::strcmp(mode, "usb4") == 0;
}

inline bool peer_allowed(int fd) {
    const char *address = std::getenv("HALO_RPC_ALLOWED_PEER");
    if (!address) return true;
    in_addr expected{};
    sockaddr_in peer{};
    socklen_t length = sizeof(peer);
    return inet_pton(AF_INET, address, &expected) == 1 &&
           getpeername(fd, reinterpret_cast<sockaddr *>(&peer), &length) == 0 &&
           peer.sin_family == AF_INET && peer.sin_addr.s_addr == expected.s_addr;
}

inline void check(int result) {
    if (result != U4RD_OK) {
        throw std::runtime_error(u4rd_strerror(result));
    }
}

template <typename T, void (*Release)(T *)>
class Handle {
    std::unique_ptr<T, decltype(Release)> value{nullptr, Release};

public:
    template <typename Open, typename... Args>
    void open(Open function, Args... args) {
        T *raw = nullptr;
        check(function(args..., &raw));
        value.reset(raw);
    }

    T *get() const { return value.get(); }
};

class Stream {
    using Clock = std::chrono::steady_clock;
    static constexpr auto timeout = std::chrono::seconds(10);
    static constexpr size_t chunk = 256 * 1024;
    static constexpr uint32_t tag = 0x484c4c4d;
    static constexpr std::array<char, 8> magic = {'H', 'A', 'L', 'O', 'L', 'L', 'M', 1};

    Handle<u4rd_context_t, u4rd_close> context;
    Handle<u4rd_pd_t, u4rd_dealloc_pd> pd;
    Handle<u4rd_cq_t, u4rd_destroy_cq> send_cq, recv_cq;
    Handle<u4rd_mr_t, u4rd_dereg_mr> tx, rx;
    Handle<u4rd_qp_t, u4rd_destroy_qp> connection;
    size_t rx_offset = 0;
    size_t rx_size = 0;
    uint64_t send_id = 0, recv_id = 0;
    const bool passive;

    static void bootstrap_bytes(int fd, void *data, size_t bytes, bool write) {
        auto *cursor = static_cast<unsigned char *>(data);
        while (bytes) {
            auto count = write ? ::send(fd, cursor, bytes, MSG_NOSIGNAL) : ::recv(fd, cursor, bytes, 0);
            if (count < 0 && errno == EINTR) continue;
            if (count <= 0) throw std::runtime_error("private bootstrap socket closed or timed out");
            cursor += count;
            bytes -= static_cast<size_t>(count);
        }
    }

    static u4rd_wc_t completion(const u4rd_cq_t *cq, uint64_t id, uint32_t opcode, Clock::time_point deadline) {
        while (Clock::now() < deadline) {
            size_t count = 0;
            u4rd_wc_t result{};
            check(u4rd_poll_cq(cq, 1, &result, &count));
            if (count) {
                if (result.wr_id != id || result.opcode != opcode || result.status != U4RD_WC_SUCCESS)
                    throw std::runtime_error("invalid USB4STREAM completion");
                return result;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        throw std::runtime_error("USB4STREAM completion timeout");
    }

public:
    Stream(int fd, bool server) : passive(server) {
        const char *socket = std::getenv("USB4_RDMA_SOCKET");
        if (!socket || !*socket) throw std::runtime_error("USB4_RDMA_SOCKET is required");
        timeval limit{10, 0};
        if (setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &limit, sizeof(limit)) ||
            setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &limit, sizeof(limit)))
            throw std::runtime_error("could not set bootstrap deadline");

        context.open(u4rd_open, socket);
        pd.open(u4rd_alloc_pd, context.get());
        send_cq.open(u4rd_create_cq, context.get());
        recv_cq.open(u4rd_create_cq, context.get());
        tx.open(u4rd_alloc_mr, pd.get(), chunk, U4RD_ACCESS_LOCAL_READ | U4RD_ACCESS_LOCAL_WRITE);
        rx.open(u4rd_alloc_mr, pd.get(), chunk, U4RD_ACCESS_LOCAL_READ | U4RD_ACCESS_LOCAL_WRITE);

        auto header = magic;
        bootstrap_bytes(fd, header.data(), header.size(), !server);
        if (header != magic) throw std::runtime_error("incompatible USB4STREAM peer");
        u4rd_endpoint_handle_t endpoint{};
        if (server) {
            Handle<u4rd_listener_t, u4rd_close_listener> listener;
            listener.open(u4rd_listen, pd.get());
            check(u4rd_listener_handle(listener.get(), &endpoint));
            bootstrap_bytes(fd, header.data(), header.size(), true);
            bootstrap_bytes(fd, endpoint.bytes, sizeof(endpoint.bytes), true);
            connection.open(u4rd_accept, listener.get(), send_cq.get(), recv_cq.get(), uint64_t{10000});
        } else {
            bootstrap_bytes(fd, header.data(), header.size(), false);
            if (header != magic) throw std::runtime_error("incompatible USB4STREAM peer");
            bootstrap_bytes(fd, endpoint.bytes, sizeof(endpoint.bytes), false);
            connection.open(u4rd_connect, pd.get(), &endpoint, send_cq.get(), recv_cq.get());
        }
        ::shutdown(fd, SHUT_RDWR);
    }

    bool send(const void *data, size_t size) {
        try {
            auto *cursor = static_cast<const char *>(data);
            while (size) {
                const auto bytes = std::min(size, chunk);
                std::memcpy(u4rd_mr_addr(tx.get()), cursor, bytes);
                check(u4rd_post_send(connection.get(), ++send_id, tx.get(), 0, bytes, tag));
                auto result = completion(send_cq.get(), send_id, U4RD_WC_SEND, Clock::now() + timeout);
                if (result.byte_len != bytes) return false;
                cursor += bytes;
                size -= bytes;
            }
            return true;
        } catch (const std::exception &) {
            return false;
        }
    }

    bool recv(void *data, size_t size) {
        try {
            auto *cursor = static_cast<char *>(data);
            while (size) {
                if (rx_offset == rx_size) {
                    if (passive && size == 1) {
                        // Workers can wait indefinitely between commands. A
                        // peek owns no buffer and detects a closed connection.
                        int ready = 0;
                        while (!ready) {
                            check(u4rd_peek_recv(connection.get(), tag, &ready));
                            if (!ready) std::this_thread::sleep_for(std::chrono::microseconds(200));
                        }
                    }
                    check(u4rd_post_recv(connection.get(), ++recv_id, rx.get(), 0, chunk, tag));
                    auto result = completion(recv_cq.get(), recv_id, U4RD_WC_RECV, Clock::now() + timeout);
                    if (!result.byte_len || result.byte_len > chunk || result.tag_or_imm != tag) return false;
                    rx_offset = 0;
                    rx_size = result.byte_len;
                }
                const auto bytes = std::min(size, rx_size - rx_offset);
                std::memcpy(cursor, static_cast<const char *>(u4rd_mr_addr(rx.get())) + rx_offset, bytes);
                cursor += bytes;
                size -= bytes;
                rx_offset += bytes;
            }
            return true;
        } catch (const std::exception &) {
            return false;
        }
    }
};

}  // namespace halo
