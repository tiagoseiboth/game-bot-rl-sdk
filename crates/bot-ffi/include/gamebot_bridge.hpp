#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <winsock2.h>
#include <ws2tcpip.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#pragma comment(lib, "ws2_32.lib")

namespace gamebot {

constexpr uint32_t BRIDGE_PROTOCOL_VERSION = 1;
constexpr uint32_t BRIDGE_MAX_FRAME_BYTES = 64u * 1024u * 1024u;

constexpr uint8_t TAG_HANDSHAKE_REQ = 0x01;
constexpr uint8_t TAG_HANDSHAKE_RESP = 0x02;
constexpr uint8_t TAG_RESET_REQ = 0x03;
constexpr uint8_t TAG_STEP_RESP = 0x04;
constexpr uint8_t TAG_STEP_REQ = 0x05;
constexpr uint8_t TAG_CLOSE_REQ = 0x06;
constexpr uint8_t TAG_CLOSE_ACK = 0x07;
constexpr uint8_t TAG_ERROR_RESP = 0xFF;

struct StepSnapshot {
    std::vector<uint64_t> agent_ids;
    std::vector<float> obs;
    std::vector<uint8_t> masks;
    std::vector<float> rewards;
    std::vector<uint8_t> terminated;
    std::vector<uint8_t> truncated;
};

class BridgeGameEnv {
public:
    virtual ~BridgeGameEnv() = default;
    virtual std::string spec_json() const = 0;
    virtual uint32_t obs_dim() const = 0;
    virtual uint32_t mask_size() const = 0;
    virtual uint32_t discrete_branches() const = 0;
    virtual uint32_t continuous_dim() const = 0;
    virtual StepSnapshot reset(uint64_t seed) = 0;
    virtual StepSnapshot step(
        const std::vector<int32_t>& discrete,
        const std::vector<float>& continuous
    ) = 0;
};

namespace detail {

struct WsaGuard {
    bool ok = false;
    WsaGuard() {
        WSADATA wsa{};
        ok = (WSAStartup(MAKEWORD(2, 2), &wsa) == 0);
    }
    ~WsaGuard() {
        if (ok) {
            WSACleanup();
        }
    }
    WsaGuard(const WsaGuard&) = delete;
    WsaGuard& operator=(const WsaGuard&) = delete;
};

struct SocketGuard {
    SOCKET sock = INVALID_SOCKET;
    explicit SocketGuard(SOCKET s = INVALID_SOCKET) : sock(s) {}
    ~SocketGuard() {
        if (sock != INVALID_SOCKET) {
            closesocket(sock);
        }
    }
    SocketGuard(const SocketGuard&) = delete;
    SocketGuard& operator=(const SocketGuard&) = delete;
};

template <typename T>
inline void append_le(std::vector<uint8_t>& out, T val) {
    uint8_t buf[sizeof(T)];
    std::memcpy(buf, &val, sizeof(T));
    out.insert(out.end(), buf, buf + sizeof(T));
}

template <typename T>
inline bool read_le(const uint8_t* data, size_t len, size_t& pos, T& out) {
    if (pos + sizeof(T) > len) {
        return false;
    }
    std::memcpy(&out, data + pos, sizeof(T));
    pos += sizeof(T);
    return true;
}

inline bool send_all(SOCKET s, const uint8_t* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        int chunk = static_cast<int>(len - sent);
        int n = send(s, reinterpret_cast<const char*>(data + sent), chunk, 0);
        if (n <= 0) {
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    return true;
}

inline bool recv_all(SOCKET s, uint8_t* data, size_t len) {
    size_t got = 0;
    while (got < len) {
        int chunk = static_cast<int>(len - got);
        int n = recv(s, reinterpret_cast<char*>(data + got), chunk, 0);
        if (n <= 0) {
            return false;
        }
        got += static_cast<size_t>(n);
    }
    return true;
}

inline bool write_frame(SOCKET s, uint8_t tag, const std::vector<uint8_t>& payload) {
    const uint32_t body_len = 1u + static_cast<uint32_t>(payload.size());
    std::vector<uint8_t> wire;
    wire.reserve(4u + body_len);
    append_le<uint32_t>(wire, body_len);
    wire.push_back(tag);
    wire.insert(wire.end(), payload.begin(), payload.end());
    return send_all(s, wire.data(), wire.size());
}

inline bool write_error(SOCKET s, const std::string& msg) {
    std::vector<uint8_t> payload;
    payload.reserve(4 + msg.size());
    append_le<uint32_t>(payload, static_cast<uint32_t>(msg.size()));
    payload.insert(payload.end(), msg.begin(), msg.end());
    return write_frame(s, TAG_ERROR_RESP, payload);
}

inline bool write_step_resp(SOCKET s, const StepSnapshot& snap, uint32_t obs_dim, uint32_t mask_size) {
    const uint32_t n = static_cast<uint32_t>(snap.agent_ids.size());
    std::vector<uint8_t> payload;
    payload.reserve(12u + n * (8u + obs_dim * 4u + mask_size + 6u));
    append_le<uint32_t>(payload, n);
    append_le<uint32_t>(payload, obs_dim);
    append_le<uint32_t>(payload, mask_size);
    for (uint64_t id : snap.agent_ids) {
        append_le<uint64_t>(payload, id);
    }
    for (float v : snap.obs) {
        append_le<float>(payload, v);
    }
    payload.insert(payload.end(), snap.masks.begin(), snap.masks.end());
    for (float r : snap.rewards) {
        append_le<float>(payload, r);
    }
    payload.insert(payload.end(), snap.terminated.begin(), snap.terminated.end());
    payload.insert(payload.end(), snap.truncated.begin(), snap.truncated.end());
    return write_frame(s, TAG_STEP_RESP, payload);
}

} // namespace detail

class BridgeServer {
public:
    static int serve_stdio_ready(BridgeGameEnv& env) {
        detail::WsaGuard wsa;
        if (!wsa.ok) {
            std::fprintf(stderr, "WSAStartup failed\n");
            return 1;
        }

        detail::SocketGuard listener(socket(AF_INET, SOCK_STREAM, IPPROTO_TCP));
        if (listener.sock == INVALID_SOCKET) {
            std::fprintf(stderr, "socket() failed\n");
            return 1;
        }

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(0);
        inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);

        if (bind(listener.sock, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == SOCKET_ERROR) {
            std::fprintf(stderr, "bind() failed\n");
            return 1;
        }
        if (listen(listener.sock, 1) == SOCKET_ERROR) {
            std::fprintf(stderr, "listen() failed\n");
            return 1;
        }

        sockaddr_in bound{};
        int bound_len = sizeof(bound);
        if (getsockname(listener.sock, reinterpret_cast<sockaddr*>(&bound), &bound_len) == SOCKET_ERROR) {
            std::fprintf(stderr, "getsockname() failed\n");
            return 1;
        }
        const uint16_t port = ntohs(bound.sin_port);
        std::printf("READY %u\n", static_cast<unsigned>(port));
        std::fflush(stdout);

        detail::SocketGuard client(accept(listener.sock, nullptr, nullptr));
        if (client.sock == INVALID_SOCKET) {
            std::fprintf(stderr, "accept() failed\n");
            return 1;
        }
        BOOL nodelay = TRUE;
        setsockopt(client.sock, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));

        bool handshaken = false;
        uint32_t expected_agents = 0;
        bool has_agents = false;

        for (;;) {
            uint8_t len_bytes[4];
            if (!detail::recv_all(client.sock, len_bytes, 4)) {
                return 0;
            }
            uint32_t body_len = 0;
            std::memcpy(&body_len, len_bytes, 4);
            if (body_len == 0 || body_len > BRIDGE_MAX_FRAME_BYTES) {
                std::fprintf(stderr, "invalid frame length: %u\n", body_len);
                return 1;
            }

            std::vector<uint8_t> body(body_len);
            if (!detail::recv_all(client.sock, body.data(), body_len)) {
                return 0;
            }

            const uint8_t tag = body[0];
            const uint8_t* pdata = body.data() + 1;
            const size_t plen = body.size() - 1;
            size_t pos = 0;

            if (tag == TAG_HANDSHAKE_REQ) {
                uint32_t ver = 0;
                if (!detail::read_le<uint32_t>(pdata, plen, pos, ver)) {
                    detail::write_error(client.sock, "malformed handshake request");
                    continue;
                }
                if (ver != BRIDGE_PROTOCOL_VERSION) {
                    detail::write_error(client.sock, "protocol version mismatch");
                    continue;
                }
                const std::string spec = env.spec_json();
                std::vector<uint8_t> resp;
                resp.reserve(8 + spec.size());
                detail::append_le<uint32_t>(resp, BRIDGE_PROTOCOL_VERSION);
                detail::append_le<uint32_t>(resp, static_cast<uint32_t>(spec.size()));
                resp.insert(resp.end(), spec.begin(), spec.end());
                handshaken = true;
                if (!detail::write_frame(client.sock, TAG_HANDSHAKE_RESP, resp)) {
                    return 1;
                }
            } else if (tag == TAG_RESET_REQ) {
                if (!handshaken) {
                    detail::write_error(client.sock, "handshake required before reset");
                    continue;
                }
                uint64_t seed = 0;
                if (!detail::read_le<uint64_t>(pdata, plen, pos, seed)) {
                    detail::write_error(client.sock, "malformed reset request");
                    continue;
                }
                StepSnapshot snap = env.reset(seed);
                expected_agents = static_cast<uint32_t>(snap.agent_ids.size());
                has_agents = true;
                if (!detail::write_step_resp(client.sock, snap, env.obs_dim(), env.mask_size())) {
                    return 1;
                }
            } else if (tag == TAG_STEP_REQ) {
                if (!handshaken) {
                    detail::write_error(client.sock, "handshake required before step");
                    continue;
                }
                uint32_t n_agents = 0, branches = 0, cont_dim = 0, d_len = 0, c_len = 0;
                if (!detail::read_le<uint32_t>(pdata, plen, pos, n_agents) ||
                    !detail::read_le<uint32_t>(pdata, plen, pos, branches) ||
                    !detail::read_le<uint32_t>(pdata, plen, pos, cont_dim) ||
                    !detail::read_le<uint32_t>(pdata, plen, pos, d_len) ||
                    !detail::read_le<uint32_t>(pdata, plen, pos, c_len)) {
                    detail::write_error(client.sock, "malformed step header");
                    continue;
                }
                if (branches != env.discrete_branches() ||
                    cont_dim != env.continuous_dim() ||
                    d_len != n_agents * branches ||
                    c_len != n_agents * cont_dim ||
                    (has_agents && n_agents != expected_agents)) {
                    detail::write_error(client.sock, "step action dimension mismatch");
                    continue;
                }
                std::vector<int32_t> discrete(d_len);
                for (uint32_t i = 0; i < d_len; ++i) {
                    if (!detail::read_le<int32_t>(pdata, plen, pos, discrete[i])) {
                        detail::write_error(client.sock, "truncated discrete actions");
                        break;
                    }
                }
                std::vector<float> continuous(c_len);
                for (uint32_t i = 0; i < c_len; ++i) {
                    if (!detail::read_le<float>(pdata, plen, pos, continuous[i])) {
                        detail::write_error(client.sock, "truncated continuous actions");
                        break;
                    }
                }
                StepSnapshot snap = env.step(discrete, continuous);
                expected_agents = static_cast<uint32_t>(snap.agent_ids.size());
                has_agents = true;
                if (!detail::write_step_resp(client.sock, snap, env.obs_dim(), env.mask_size())) {
                    return 1;
                }
            } else if (tag == TAG_CLOSE_REQ) {
                detail::write_frame(client.sock, TAG_CLOSE_ACK, {});
                return 0;
            } else {
                detail::write_error(client.sock, "unknown request tag");
            }
        }
    }
};

} // namespace gamebot
