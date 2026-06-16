/* main code: SPSC ring buffer*/
#pragma once

#include <atomic>
#include <cstddef>
#include <optional> //


template <typename T, std::size_t Capacity>


class SPSCQueue {

public:
    SPSCQueue() : _head(0), _tail(0) {}

    bool enqueue(const T &v)
    {
        const auto tail = _tail.load(std::memory_order_relaxed);
        const auto next = tail + 1;
        if (next - _head.load(std::memory_order_acquire) > Capacity)
            return false; // full
        _buf[tail & mask()] = v;
        _tail.store(next, std::memory_order_release);
        return true;
    }

    bool dequeue(T &out)
    {
        const auto head = _head.load(std::memory_order_relaxed);
        if (head == _tail.load(std::memory_order_acquire))
            return false; // empty
        out = std::move(_buf[head & mask()]);
        _head.store(head + 1, std::memory_order_release);
        return true;
    }

    static constexpr std::size_t capacity() { return Capacity; }

private:
    static constexpr std::size_t mask() { return Capacity - 1; }

    alignas(64) std::atomic<std::size_t> _head;
    char _pad1[64 - sizeof(_head)];
    alignas(64) std::atomic<std::size_t> _tail;
    char _pad2[64 - sizeof(_tail)];

    alignas(64) T _buf[Capacity];
};
