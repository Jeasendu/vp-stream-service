/**
 * @file event_hub.cpp
 * @brief 事件总线实现：内存 latest 缓存 + SSE 队列 +（Linux）简易 WebSocket。
 */

#include "event_hub.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <sstream>
#include <thread>

#include "../utils/logger/vp_logger.h"

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
using socket_t = SOCKET;
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <unistd.h>
using socket_t = int;
static constexpr socket_t INVALID_SOCKET_FD = -1;
#endif

namespace vp_services {
namespace {

std::string b64_encode(const unsigned char* data, size_t len) {
    static const char* kChars =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((len + 2) / 3 * 4);
    unsigned char a3[3];
    unsigned char a4[4];
    size_t i = 0;
    while (len--) {
        a3[i++] = *(data++);
        if (i == 3) {
            a4[0] = (a3[0] & 0xfc) >> 2;
            a4[1] = ((a3[0] & 0x03) << 4) + ((a3[1] & 0xf0) >> 4);
            a4[2] = ((a3[1] & 0x0f) << 2) + ((a3[2] & 0xc0) >> 6);
            a4[3] = a3[2] & 0x3f;
            for (int j = 0; j < 4; ++j) out.push_back(kChars[a4[j]]);
            i = 0;
        }
    }
    if (i) {
        for (size_t j = i; j < 3; ++j) a3[j] = 0;
        a4[0] = (a3[0] & 0xfc) >> 2;
        a4[1] = ((a3[0] & 0x03) << 4) + ((a3[1] & 0xf0) >> 4);
        a4[2] = ((a3[1] & 0x0f) << 2) + ((a3[2] & 0xc0) >> 6);
        a4[3] = a3[2] & 0x3f;
        for (size_t j = 0; j < i + 1; ++j) out.push_back(kChars[a4[j]]);
        while (i++ < 3) out.push_back('=');
    }
    return out;
}

// 最小 SHA1（WebSocket 握手）
class Sha1 {
public:
    Sha1() { reset(); }
    void update(const unsigned char* data, size_t len) {
        for (size_t i = 0; i < len; ++i) {
            block_[block_len_++] = data[i];
            if (block_len_ == 64) {
                transform();
                bit_len_ += 512;
                block_len_ = 0;
            }
        }
    }
    void update(const std::string& s) {
        update(reinterpret_cast<const unsigned char*>(s.data()), s.size());
    }
    std::array<unsigned char, 20> final() {
        uint64_t total = bit_len_ + block_len_ * 8;
        block_[block_len_++] = 0x80;
        if (block_len_ > 56) {
            while (block_len_ < 64) block_[block_len_++] = 0;
            transform();
            block_len_ = 0;
        }
        while (block_len_ < 56) block_[block_len_++] = 0;
        for (int i = 7; i >= 0; --i) block_[block_len_++] = (total >> (i * 8)) & 0xff;
        transform();
        std::array<unsigned char, 20> out{};
        for (int i = 0; i < 5; ++i) {
            out[i * 4] = (state_[i] >> 24) & 0xff;
            out[i * 4 + 1] = (state_[i] >> 16) & 0xff;
            out[i * 4 + 2] = (state_[i] >> 8) & 0xff;
            out[i * 4 + 3] = state_[i] & 0xff;
        }
        return out;
    }

private:
    void reset() {
        state_[0] = 0x67452301;
        state_[1] = 0xEFCDAB89;
        state_[2] = 0x98BADCFE;
        state_[3] = 0x10325476;
        state_[4] = 0xC3D2E1F0;
        block_len_ = 0;
        bit_len_ = 0;
    }
    static uint32_t rol(uint32_t v, uint32_t n) { return (v << n) | (v >> (32 - n)); }
    void transform() {
        uint32_t w[80];
        for (int i = 0; i < 16; ++i) {
            w[i] = (block_[i * 4] << 24) | (block_[i * 4 + 1] << 16) |
                   (block_[i * 4 + 2] << 8) | block_[i * 4 + 3];
        }
        for (int i = 16; i < 80; ++i) w[i] = rol(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
        uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3], e = state_[4];
        for (int i = 0; i < 80; ++i) {
            uint32_t f, k;
            if (i < 20) {
                f = (b & c) | ((~b) & d);
                k = 0x5A827999;
            } else if (i < 40) {
                f = b ^ c ^ d;
                k = 0x6ED9EBA1;
            } else if (i < 60) {
                f = (b & c) | (b & d) | (c & d);
                k = 0x8F1BBCDC;
            } else {
                f = b ^ c ^ d;
                k = 0xCA62C1D6;
            }
            uint32_t temp = rol(a, 5) + f + e + k + w[i];
            e = d;
            d = c;
            c = rol(b, 30);
            b = a;
            a = temp;
        }
        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
    }
    uint32_t state_[5]{};
    unsigned char block_[64]{};
    size_t block_len_ = 0;
    uint64_t bit_len_ = 0;
};

std::string ws_accept_key(const std::string& client_key) {
    Sha1 sha;
    sha.update(client_key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11");
    auto dig = sha.final();
    return b64_encode(dig.data(), dig.size());
}

bool set_nonblock(socket_t fd) {
#ifdef _WIN32
    u_long mode = 1;
    return ioctlsocket(fd, FIONBIO, &mode) == 0;
#else
    int flags = fcntl(fd, F_GETFL, 0);
    return flags >= 0 && fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0;
#endif
}

void close_fd(socket_t fd) {
#ifdef _WIN32
    closesocket(fd);
#else
    ::close(fd);
#endif
}

bool send_all(socket_t fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
#ifdef _WIN32
        int n = ::send(fd, data + sent, static_cast<int>(len - sent), 0);
#else
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
#endif
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool send_ws_text(socket_t fd, const std::string& msg) {
    std::string frame;
    frame.push_back(static_cast<char>(0x81));  // FIN + text
    const size_t n = msg.size();
    if (n < 126) {
        frame.push_back(static_cast<char>(n));
    } else if (n <= 0xFFFF) {
        frame.push_back(126);
        frame.push_back(static_cast<char>((n >> 8) & 0xff));
        frame.push_back(static_cast<char>(n & 0xff));
    } else {
        frame.push_back(127);
        for (int i = 7; i >= 0; --i) frame.push_back(static_cast<char>((n >> (i * 8)) & 0xff));
    }
    frame.append(msg);
    return send_all(fd, frame.data(), frame.size());
}

std::string extract_header(const std::string& req, const std::string& key) {
    const std::string needle = key + ":";
    auto pos = req.find(needle);
    if (pos == std::string::npos) {
        auto lower = key;
        std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
        pos = req.find(lower + ":");
        if (pos == std::string::npos) return {};
    }
    pos = req.find(':', pos);
    if (pos == std::string::npos) return {};
    ++pos;
    while (pos < req.size() && (req[pos] == ' ' || req[pos] == '\t')) ++pos;
    auto end = req.find("\r\n", pos);
    if (end == std::string::npos) end = req.size();
    return req.substr(pos, end - pos);
}

}  // namespace

EventHub& EventHub::instance() {
    static EventHub hub;
    return hub;
}

void EventHub::start(int ws_port) {
    if (running_.exchange(true)) return;
    ws_port_ = ws_port;
#ifdef _WIN32
    WSADATA wsa;
    WSAStartup(MAKEWORD(2, 2), &wsa);
#endif
    ws_thread_ = std::thread(&EventHub::ws_thread_main, this);
    VP_INFO("[event_hub] WS starting on :" + std::to_string(ws_port));
}

void EventHub::stop() {
    if (!running_.exchange(false)) return;
    if (listen_fd_ >= 0) {
        close_fd(static_cast<socket_t>(listen_fd_));
        listen_fd_ = -1;
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (int fd : ws_clients_) close_fd(static_cast<socket_t>(fd));
        ws_clients_.clear();
        sse_clients_.clear();
    }
    sse_cv_.notify_all();
    if (ws_thread_.joinable()) ws_thread_.join();
}

void EventHub::publish(const std::string& output_url, const std::string& json) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!output_url.empty()) latest_[output_url] = json;
    broadcast_locked(json);
}

std::string EventHub::latest(const std::string& output_url) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = latest_.find(output_url);
    return it == latest_.end() ? std::string{} : it->second;
}

EventHub::SseQueue EventHub::subscribe_sse() {
    auto q = std::make_shared<std::deque<std::string>>();
    std::lock_guard<std::mutex> lock(mutex_);
    sse_clients_.push_back(q);
    return q;
}

void EventHub::unsubscribe_sse(const SseQueue& q) {
    std::lock_guard<std::mutex> lock(mutex_);
    sse_clients_.erase(std::remove(sse_clients_.begin(), sse_clients_.end(), q), sse_clients_.end());
}

bool EventHub::wait_sse(const SseQueue& q, std::string& out, int timeout_ms) {
    std::unique_lock<std::mutex> lock(mutex_);
    if (!q) return false;
    if (sse_cv_.wait_for(lock, std::chrono::milliseconds(timeout_ms), [&] {
            return !running_.load() || (q && !q->empty());
        })) {
        if (!running_.load()) return false;
        if (q->empty()) return false;
        out = std::move(q->front());
        q->pop_front();
        return true;
    }
    // 心跳空包，保持连接
    out.clear();
    return true;
}

void EventHub::broadcast_locked(const std::string& json) {
    for (auto& q : sse_clients_) {
        if (!q) continue;
        q->push_back(json);
        while (q->size() > 8) q->pop_front();  // 慢客户端丢旧
    }
    sse_cv_.notify_all();

    std::vector<int> alive;
    alive.reserve(ws_clients_.size());
    for (int fd : ws_clients_) {
        if (send_ws_text(static_cast<socket_t>(fd), json)) alive.push_back(fd);
        else close_fd(static_cast<socket_t>(fd));
    }
    ws_clients_.swap(alive);
}

void EventHub::ws_thread_main() {
#ifndef _WIN32
    listen_fd_ = static_cast<int>(::socket(AF_INET, SOCK_STREAM, 0));
    if (listen_fd_ < 0) {
        VP_ERROR("[event_hub] socket failed");
        return;
    }
    int yes = 1;
    setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons(static_cast<uint16_t>(ws_port_.load()));
    if (bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0 ||
        listen(listen_fd_, 16) < 0) {
        VP_ERROR("[event_hub] bind/listen :" + std::to_string(ws_port_.load()) + " failed");
        close_fd(listen_fd_);
        listen_fd_ = -1;
        return;
    }
    set_nonblock(listen_fd_);
    VP_INFO("[event_hub] WebSocket listen :" + std::to_string(ws_port_.load()));

    while (running_.load()) {
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(listen_fd_, &rfds);
        int maxfd = listen_fd_;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            for (int fd : ws_clients_) {
                FD_SET(fd, &rfds);
                if (fd > maxfd) maxfd = fd;
            }
        }
        timeval tv{1, 0};
        int ready = select(maxfd + 1, &rfds, nullptr, nullptr, &tv);
        if (ready < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (ready == 0) continue;

        if (FD_ISSET(listen_fd_, &rfds)) {
            sockaddr_in cli{};
            socklen_t clen = sizeof(cli);
            int cfd = static_cast<int>(accept(listen_fd_, reinterpret_cast<sockaddr*>(&cli), &clen));
            if (cfd >= 0) {
                set_nonblock(cfd);
                // 读握手
                std::string req;
                char buf[2048];
                for (int i = 0; i < 50; ++i) {
                    ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
                    if (n > 0) {
                        req.append(buf, buf + n);
                        if (req.find("\r\n\r\n") != std::string::npos) break;
                    } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                        usleep(10000);
                    } else {
                        break;
                    }
                }
                const std::string key = extract_header(req, "Sec-WebSocket-Key");
                if (!key.empty()) {
                    const std::string accept = ws_accept_key(key);
                    std::ostringstream oss;
                    oss << "HTTP/1.1 101 Switching Protocols\r\n"
                        << "Upgrade: websocket\r\n"
                        << "Connection: Upgrade\r\n"
                        << "Sec-WebSocket-Accept: " << accept << "\r\n\r\n";
                    if (send_all(cfd, oss.str().data(), oss.str().size())) {
                        std::lock_guard<std::mutex> lock(mutex_);
                        ws_clients_.push_back(cfd);
                        VP_INFO("[event_hub] WS client connected, total=" +
                                std::to_string(ws_clients_.size()));
                        cfd = -1;
                    }
                }
                if (cfd >= 0) close_fd(cfd);
            }
        }

        // 消费客户端数据（忽略内容；断开则剔除）
        std::vector<int> drop;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            for (int fd : ws_clients_) {
                if (!FD_ISSET(fd, &rfds)) continue;
                char tmp[1024];
                ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                if (n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK)) {
                    drop.push_back(fd);
                }
            }
            if (!drop.empty()) {
                ws_clients_.erase(
                    std::remove_if(ws_clients_.begin(), ws_clients_.end(),
                                   [&](int fd) {
                                       if (std::find(drop.begin(), drop.end(), fd) != drop.end()) {
                                           close_fd(fd);
                                           return true;
                                       }
                                       return false;
                                   }),
                    ws_clients_.end());
            }
        }
    }

    if (listen_fd_ >= 0) {
        close_fd(listen_fd_);
        listen_fd_ = -1;
    }
#else
    VP_WARN("[event_hub] WS server is Linux-only in this build; SSE/HTTP still work");
    while (running_.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
#endif
}

}
