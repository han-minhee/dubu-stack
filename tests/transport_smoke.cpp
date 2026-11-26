// SPDX-License-Identifier: MIT
#include "halo-stream.hpp"
#include <cassert>
#include <cstdio>
#include <string>
#include <unistd.h>
#include <vector>

int main(int argc, char **argv) {
    assert(argc >= 2);
    const bool server = std::string(argv[1]) == "server";
    const bool incompatible = std::string(argv[1]) == "incompatible";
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
    } else {
        assert(connect(fd, reinterpret_cast<sockaddr *>(&local), sizeof(local)) == 0);
        if (incompatible) {
            const char unrecognized[8] = "BADPEER";
            assert(send(fd, unrecognized, sizeof(unrecognized), 0) == sizeof(unrecognized));
            char response{};
            assert(recv(fd, &response, 1, 0) == 0);
            close(fd);
            return 0;
        }
    }
    try {
        halo::Stream stream(connection, server);
        close(connection);
        std::vector<unsigned char> data(768 * 1024 + 17);
        if (server) {
            unsigned char first{};
            assert(stream.recv(&first, 1));
            assert(first == 42);
            assert(stream.recv(data.data(), 11));
            assert(stream.recv(data.data() + 11, data.size() - 11));
            assert(stream.send(data.data(), data.size()));
        } else {
            // An idle RPC session must survive the per-transfer deadline.
            std::this_thread::sleep_for(std::chrono::seconds(11));
            unsigned char first = 42;
            auto original = data;
            for (size_t i = 0; i < data.size(); ++i) {
                original[i] = static_cast<unsigned char>(i % 251);
            }
            assert(stream.send(&first, 1));
            assert(stream.send(original.data(), original.size()));
            assert(stream.recv(data.data(), data.size()));
            assert(data == original);
        }
        return 0;
    } catch (const std::exception &error) {
        close(connection);
        std::fprintf(stderr, "%s\n", error.what());
        return 2;
    }
}
