#pragma once

#include <vector>
#include <algorithm>
#include <cstddef>
#include <unordered_map>

class IndexedMaxHeap {
public:
    struct HeapEntry {
        double dq;
        int i;
        int j;
    };

private:
    std::vector<HeapEntry> heap;
    std::unordered_map<long long, int> pair_to_idx;
    int capacity_n;

    static inline long long make_key(int i, int j) {
        int a = std::min(i, j);
        int b = std::max(i, j);
        return ((long long)a << 32) | (unsigned int)b;
    }

public:
    IndexedMaxHeap(std::size_t capacity = 0) : capacity_n((int)capacity) {}

    bool empty() const { return heap.empty(); }
    std::size_t size() const { return heap.size(); }

    int get_index(int i, int j) const {
        if (i < 0 || j < 0 || i >= capacity_n || j >= capacity_n) return -1;
        auto it = pair_to_idx.find(make_key(i, j));
        return it == pair_to_idx.end() ? -1 : it->second;
    }

    void push(double dq, int i, int j) {
        int a = std::min(i, j);
        int b = std::max(i, j);
        if (a < 0 || b < 0 || a >= capacity_n || b >= capacity_n) return;

        const auto key = make_key(a, b);
        auto it = pair_to_idx.find(key);
        if (it != pair_to_idx.end()) {
            update_at(it->second, dq);
            return;
        }

        pair_to_idx.emplace(key, (int)heap.size());
        heap.push_back({dq, a, b});
        sift_up(heap.size() - 1);
    }

    void update(double dq, int i, int j) {
        int idx = get_index(i, j);
        if (idx >= 0) update_at(idx, dq);
    }

    void remove(int i, int j) {
        int idx = get_index(i, j);
        if (idx < 0) return;
        pair_to_idx.erase(make_key(i, j));
        const auto last = heap.back();
        heap.pop_back();
        if ((std::size_t)idx == heap.size()) return;
        heap[idx] = last;
        pair_to_idx.at(make_key(last.i, last.j)) = idx;
        if (idx > 0 && last.dq > heap[(idx - 1) / 2].dq)
            sift_up(idx);
        else
            sift_down(idx);
    }

    HeapEntry pop() {
        HeapEntry result = heap[0];
        remove(result.i, result.j);
        return result;
    }

    const HeapEntry& top() const { return heap[0]; }

private:
    void update_at(std::size_t idx, double dq) {
        const double old = heap[idx].dq;
        heap[idx].dq = dq;
        if (dq > old) sift_up(idx);
        if (dq < old) sift_down(idx);
    }

    void swap_entries(std::size_t a, std::size_t b) {
        std::swap(heap[a], heap[b]);
        pair_to_idx.at(make_key(heap[a].i, heap[a].j)) = (int)a;
        pair_to_idx.at(make_key(heap[b].i, heap[b].j)) = (int)b;
    }

    void sift_up(std::size_t idx) {
        while (idx > 0) {
            std::size_t parent = (idx - 1) >> 1;
            if (heap[parent].dq >= heap[idx].dq) break;

            swap_entries(parent, idx);
            idx = parent;
        }
    }

    void sift_down(std::size_t idx) {
        std::size_t n = heap.size();
        while (true) {
            std::size_t largest = idx;
            std::size_t left = idx * 2 + 1;
            std::size_t right = idx * 2 + 2;

            if (left < n && heap[left].dq > heap[largest].dq) {
                largest = left;
            }
            if (right < n && heap[right].dq > heap[largest].dq) {
                largest = right;
            }

            if (largest == idx) break;

            swap_entries(largest, idx);
            idx = largest;
        }
    }
};
