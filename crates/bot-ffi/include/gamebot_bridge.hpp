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
        reset();
    }
    void reset(SOCKET s = INVALID_SOCKET) {
        if (sock != INVALID_SOCKET) {
            closesocket(sock);
        }
        sock = s;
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
        if (n > 0) {
            sent += static_cast<size_t>(n);
            continue;
        }
        if (n == SOCKET_ERROR && WSAGetLastError() == WSAEWOULDBLOCK) {
            fd_set wfds;
            FD_ZERO(&wfds);
            FD_SET(s, &wfds);
            timeval tv{};
            tv.tv_sec = 0;
            tv.tv_usec = 5000;
            select(0, nullptr, &wfds, nullptr, &tv);
            continue;
        }
        return false;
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

inline bool dispatch_frame(
    SOCKET sock,
    BridgeGameEnv& env,
    const std::vector<uint8_t>& body,
    bool& handshaken,
    uint32_t& expected_agents,
    bool& has_agents,
    bool& should_close,
    bool& was_step
) {
    should_close = false;
    was_step = false;
    if (body.empty()) {
        return write_error(sock, "empty frame body");
    }

    const uint8_t tag = body[0];
    const uint8_t* pdata = body.data() + 1;
    const size_t plen = body.size() - 1;
    size_t pos = 0;

    if (tag == TAG_HANDSHAKE_REQ) {
        uint32_t ver = 0;
        if (!read_le<uint32_t>(pdata, plen, pos, ver)) {
            return write_error(sock, "malformed handshake request");
        }
        if (ver != BRIDGE_PROTOCOL_VERSION) {
            return write_error(sock, "protocol version mismatch");
        }
        const std::string spec = env.spec_json();
        std::vector<uint8_t> resp;
        resp.reserve(8 + spec.size());
        append_le<uint32_t>(resp, BRIDGE_PROTOCOL_VERSION);
        append_le<uint32_t>(resp, static_cast<uint32_t>(spec.size()));
        resp.insert(resp.end(), spec.begin(), spec.end());
        handshaken = true;
        return write_frame(sock, TAG_HANDSHAKE_RESP, resp);
    }
    if (tag == TAG_RESET_REQ) {
        if (!handshaken) {
            return write_error(sock, "handshake required before reset");
        }
        uint64_t seed = 0;
        if (!read_le<uint64_t>(pdata, plen, pos, seed)) {
            return write_error(sock, "malformed reset request");
        }
        StepSnapshot snap = env.reset(seed);
        expected_agents = static_cast<uint32_t>(snap.agent_ids.size());
        has_agents = true;
        return write_step_resp(sock, snap, env.obs_dim(), env.mask_size());
    }
    if (tag == TAG_STEP_REQ) {
        if (!handshaken) {
            return write_error(sock, "handshake required before step");
        }
        uint32_t n_agents = 0, branches = 0, cont_dim = 0, d_len = 0, c_len = 0;
        if (!read_le<uint32_t>(pdata, plen, pos, n_agents) ||
            !read_le<uint32_t>(pdata, plen, pos, branches) ||
            !read_le<uint32_t>(pdata, plen, pos, cont_dim) ||
            !read_le<uint32_t>(pdata, plen, pos, d_len) ||
            !read_le<uint32_t>(pdata, plen, pos, c_len)) {
            return write_error(sock, "malformed step header");
        }
        if (branches != env.discrete_branches() ||
            cont_dim != env.continuous_dim() ||
            d_len != n_agents * branches ||
            c_len != n_agents * cont_dim ||
            (has_agents && n_agents != expected_agents)) {
            return write_error(sock, "step action dimension mismatch");
        }
        std::vector<int32_t> discrete(d_len);
        for (uint32_t i = 0; i < d_len; ++i) {
            if (!read_le<int32_t>(pdata, plen, pos, discrete[i])) {
                return write_error(sock, "truncated discrete actions");
            }
        }
        std::vector<float> continuous(c_len);
        for (uint32_t i = 0; i < c_len; ++i) {
            if (!read_le<float>(pdata, plen, pos, continuous[i])) {
                return write_error(sock, "truncated continuous actions");
            }
        }
        StepSnapshot snap = env.step(discrete, continuous);
        expected_agents = static_cast<uint32_t>(snap.agent_ids.size());
        has_agents = true;
        was_step = true;
        return write_step_resp(sock, snap, env.obs_dim(), env.mask_size());
    }
    if (tag == TAG_CLOSE_REQ) {
        should_close = true;
        write_frame(sock, TAG_CLOSE_ACK, {});
        return true;
    }
    return write_error(sock, "unknown request tag");
}

} // namespace detail

enum class PollStatus {
    Idle,
    Stepped,
    Closed,
    Error,
};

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

            bool should_close = false;
            bool was_step = false;
            if (!detail::dispatch_frame(
                    client.sock, env, body, handshaken, expected_agents, has_agents, should_close, was_step)) {
                return 1;
            }
            if (should_close) {
                return 0;
            }
        }
    }
};

/// Non-blocking TCP bridge server designed to be polled inside an existing C++ game/render loop.
class NonBlockingBridgeServer {
public:
    NonBlockingBridgeServer() = default;
    ~NonBlockingBridgeServer() {
        stop();
    }
    NonBlockingBridgeServer(const NonBlockingBridgeServer&) = delete;
    NonBlockingBridgeServer& operator=(const NonBlockingBridgeServer&) = delete;

    bool start(uint16_t requested_port = 0, const char* bind_ip = "127.0.0.1", bool announce_ready = false) {
        stop();
        if (!wsa_.ok) {
            return false;
        }

        detail::SocketGuard listener(socket(AF_INET, SOCK_STREAM, IPPROTO_TCP));
        if (listener.sock == INVALID_SOCKET) {
            return false;
        }

        u_long nonblock = 1;
        if (ioctlsocket(listener.sock, FIONBIO, &nonblock) == SOCKET_ERROR) {
            return false;
        }

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(requested_port);
        const char* ip = (bind_ip != nullptr) ? bind_ip : "127.0.0.1";
        if (inet_pton(AF_INET, ip, &addr.sin_addr) != 1) {
            return false;
        }

        if (bind(listener.sock, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == SOCKET_ERROR) {
            return false;
        }
        if (listen(listener.sock, 1) == SOCKET_ERROR) {
            return false;
        }

        sockaddr_in bound{};
        int bound_len = sizeof(bound);
        if (getsockname(listener.sock, reinterpret_cast<sockaddr*>(&bound), &bound_len) == SOCKET_ERROR) {
            return false;
        }

        listener_.reset(listener.sock);
        listener.sock = INVALID_SOCKET;
        port_ = ntohs(bound.sin_port);

        if (announce_ready) {
            std::printf("READY %u\n", static_cast<unsigned>(port_));
            std::fflush(stdout);
        }
        return true;
    }

    void stop() {
        reset_client();
        listener_.reset();
        port_ = 0;
    }

    uint16_t port() const noexcept {
        return port_;
    }

    bool is_listening() const noexcept {
        return listener_.sock != INVALID_SOCKET;
    }

    bool is_connected() const noexcept {
        return client_.sock != INVALID_SOCKET;
    }

    bool is_handshaken() const noexcept {
        return handshaken_;
    }

    uint64_t total_steps() const noexcept {
        return total_steps_;
    }

    /// Processes at most one pending connection or protocol frame without blocking the caller thread.
    PollStatus poll_once(BridgeGameEnv& env) {
        if (listener_.sock == INVALID_SOCKET) {
            return PollStatus::Error;
        }

        if (client_.sock == INVALID_SOCKET) {
            SOCKET accepted = accept(listener_.sock, nullptr, nullptr);
            if (accepted == INVALID_SOCKET) {
                const int err = WSAGetLastError();
                return (err == WSAEWOULDBLOCK) ? PollStatus::Idle : PollStatus::Error;
            }
            u_long nonblock = 1;
            if (ioctlsocket(accepted, FIONBIO, &nonblock) == SOCKET_ERROR) {
                closesocket(accepted);
                return PollStatus::Error;
            }
            BOOL nodelay = TRUE;
            setsockopt(accepted, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
            reset_client();
            client_.reset(accepted);
        }

        // Read available socket bytes up to a complete frame without blocking.
        uint8_t temp[4096];
        for (;;) {
            if (has_complete_frame()) {
                break;
            }
            const int n = recv(client_.sock, reinterpret_cast<char*>(temp), static_cast<int>(sizeof(temp)), 0);
            if (n > 0) {
                rx_buf_.insert(rx_buf_.end(), temp, temp + n);
                continue;
            }
            if (n == 0) {
                reset_client();
                return PollStatus::Closed;
            }
            const int err = WSAGetLastError();
            if (err == WSAEWOULDBLOCK) {
                break;
            }
            reset_client();
            return PollStatus::Error;
        }

        if (rx_buf_.size() < 4u) {
            return PollStatus::Idle;
        }
        uint32_t body_len = 0;
        std::memcpy(&body_len, rx_buf_.data(), 4);
        if (body_len == 0 || body_len > BRIDGE_MAX_FRAME_BYTES) {
            reset_client();
            return PollStatus::Error;
        }
        const size_t total_len = 4u + static_cast<size_t>(body_len);
        if (rx_buf_.size() < total_len) {
            return PollStatus::Idle;
        }

        std::vector<uint8_t> body(
            rx_buf_.begin() + 4,
            rx_buf_.begin() + static_cast<std::ptrdiff_t>(total_len));
        rx_buf_.erase(rx_buf_.begin(), rx_buf_.begin() + static_cast<std::ptrdiff_t>(total_len));

        bool should_close = false;
        bool was_step = false;
        const bool write_ok = detail::dispatch_frame(
            client_.sock,
            env,
            body,
            handshaken_,
            expected_agents_,
            has_agents_,
            should_close,
            was_step);
        if (was_step) {
            total_steps_ += 1;
        }
        if (should_close) {
            reset_client();
            return PollStatus::Closed;
        }
        if (!write_ok) {
            reset_client();
            return PollStatus::Error;
        }
        return PollStatus::Stepped;
    }

    /// Processes queued control frames plus up to `max_steps` simulation steps in this render tick.
    uint32_t poll_up_to(BridgeGameEnv& env, uint32_t max_steps, PollStatus* out_last_status = nullptr) {
        const uint64_t start_steps = total_steps_;
        const uint32_t frame_cap = (max_steps == 0 ? 1u : max_steps) + 16u;
        PollStatus last = PollStatus::Idle;
        for (uint32_t i = 0; i < frame_cap; ++i) {
            if (max_steps > 0 && (total_steps_ - start_steps) >= max_steps) {
                break;
            }
            last = poll_once(env);
            if (last == PollStatus::Idle || last == PollStatus::Closed || last == PollStatus::Error) {
                break;
            }
        }
        if (out_last_status != nullptr) {
            *out_last_status = last;
        }
        return static_cast<uint32_t>(total_steps_ - start_steps);
    }

private:
    bool has_complete_frame() const noexcept {
        if (rx_buf_.size() < 4u) {
            return false;
        }
        uint32_t body_len = 0;
        std::memcpy(&body_len, rx_buf_.data(), 4);
        if (body_len == 0 || body_len > BRIDGE_MAX_FRAME_BYTES) {
            return true;
        }
        return rx_buf_.size() >= (4u + static_cast<size_t>(body_len));
    }

    void reset_client() {
        client_.reset();
        handshaken_ = false;
        expected_agents_ = 0;
        has_agents_ = false;
        rx_buf_.clear();
    }

    detail::WsaGuard wsa_{};
    detail::SocketGuard listener_{};
    detail::SocketGuard client_{};
    uint16_t port_ = 0;
    bool handshaken_ = false;
    uint32_t expected_agents_ = 0;
    bool has_agents_ = false;
    uint64_t total_steps_ = 0;
    std::vector<uint8_t> rx_buf_{};
};

} // namespace gamebot
