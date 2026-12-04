// SPDX-License-Identifier: MIT
#include "unsown-stream.hpp"
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <future>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

int main(int argc, char **argv) {
    assert(argc >= 2);
    const std::string mode = argv[1];
    const char *flush_complete = std::getenv("UNSOWN_TEST_FLUSH_COMPLETE");
    const bool server = mode == "server" || mode == "rogue-server";
    assert(server || mode == "client" || mode == "client-reject" || mode == "incompatible");
    const char previous[8] = {'H', 'A', 'L', 'O', 'L', 'L', 'M', 1};
    const auto port = argc >= 3 ? std::stoi(argv[2]) : 0;
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    assert(fd >= 0);
    sockaddr_in local{};
    local.sin_family = AF_INET;
    assert(inet_pton(AF_INET, argc >= 4 ? argv[3] : "127.0.0.1", &local.sin_addr) == 1);
    local.sin_port = htons(port);
    int connection = fd;
    if (server) {
        assert(bind(fd, reinterpret_cast<sockaddr *>(&local), sizeof(local)) == 0);
        assert(listen(fd, 1) == 0);
        socklen_t length = sizeof(local);
        assert(getsockname(fd, reinterpret_cast<sockaddr *>(&local), &length) == 0);
        std::printf("%u\n", ntohs(local.sin_port));
        std::fflush(stdout);
        connection = accept(fd, nullptr, nullptr);
        assert(connection >= 0);
        close(fd);
        if (!unsown::peer_allowed(connection)) {
            close(connection);
            return 2;
        }
        if (mode == "rogue-server") {
            const char current[8] = {'H', 'A', 'L', 'O', 'L', 'L', 'M', 2};
            char request[8]{};
            assert(recv(connection, request, sizeof(request), MSG_WAITALL) == sizeof(request));
            assert(std::memcmp(request, current, sizeof(request)) == 0);
            assert(send(connection, previous, sizeof(previous), MSG_NOSIGNAL) == sizeof(previous));
            assert(recv(connection, request, sizeof(request), 0) == 0);
            close(connection);
            return 0;
        }
    } else {
        assert(connect(fd, reinterpret_cast<sockaddr *>(&local), sizeof(local)) == 0);
        if (mode == "incompatible") {
            assert(send(fd, previous, sizeof(previous), MSG_NOSIGNAL) == sizeof(previous));
            char response{};
            assert(recv(fd, &response, 1, 0) == 0);
            close(fd);
            return 0;
        }
    }
    try {
        unsown::Stream stream(connection, server);
        assert(mode != "client-reject");
        close(connection);
        connection = -1;
        std::vector<unsigned char> data(2 * 1024 * 1024 + 17);
        uint8_t marker = 7;
        if (server) {
            assert(stream.recv(&marker, sizeof(marker)) && marker == 7);
            assert(stream.send(&marker, sizeof(marker)) && stream.flush());
            auto contender = std::async(std::launch::async, [&stream] {
                std::this_thread::sleep_for(std::chrono::seconds(1));
                return stream.flush();
            });
            assert(stream.recv_command(marker) && marker == 42);
            assert(!contender.get());
            assert(stream.recv(data.data(), 11));
            assert(stream.recv(data.data() + 11, data.size() - 11));
            assert(stream.send(data.data(), data.size()));
            assert(stream.flush());
            if (flush_complete) {
                const int marker_fd = open(flush_complete, O_CREAT | O_EXCL | O_WRONLY, 0600);
                assert(marker_fd >= 0 && close(marker_fd) == 0);
            }
            assert(!stream.recv_command(marker));
        } else {
            assert(stream.send(&marker, sizeof(marker)) && stream.flush());
            marker = 0;
            assert(stream.recv(&marker, sizeof(marker)) && marker == 7);
            // An established RPC session must survive the 30-second transfer deadline.
            std::this_thread::sleep_for(std::chrono::seconds(35));
            marker = 42;
            auto original = data;
            for (size_t i = 0; i < data.size(); ++i) {
                original[i] = static_cast<unsigned char>(i % 251);
            }
            assert(stream.send(&marker, sizeof(marker)));
            assert(stream.send(original.data(), original.size()));
            assert(stream.flush());
            assert(stream.recv(data.data(), data.size()));
            assert(data == original);
            if (flush_complete) {
                // Keep the receive queue alive until the server observes its last send completion.
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                while (access(flush_complete, F_OK) != 0) {
                    assert(std::chrono::steady_clock::now() < deadline);
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
            }
        }
        return 0;
    } catch (const std::exception &error) {
        if (connection >= 0) close(connection);
        std::fprintf(stderr, "%s\n", error.what());
        return 2;
    }
}
