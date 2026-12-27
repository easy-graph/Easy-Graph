"""Check the exact two-bucket SSSP scheduler on builds without CUDA."""

import os
import shutil
import subprocess
import sys

from pathlib import Path

import pytest


def test_bucket_numerics_and_interleavings(tmp_path):
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    header = "gpu_easygraph/functions/partitioned/sssp_frontier_epoch.h"
    root = next((p for p in Path(__file__).parents if (p / header).is_file()), None)
    if not compiler or root is None or sys.platform == "win32":
        pytest.skip("requires a source checkout and a Unix C++ compiler")
    source = tmp_path / "buckets.cpp"
    source.write_text(_PROGRAM)
    binary = tmp_path / "check"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-I",
            str(root),
            str(source),
            "-o",
            str(binary),
        ],
        check=True,
    )
    subprocess.run([str(binary)], check=True)


_PROGRAM = r"""
#include <algorithm>
#include <cassert>
#include <limits>
#include <queue>
#include <random>
#include <utility>
#include <vector>
#include "gpu_easygraph/runtime/sssp_numeric_domain.h"

int atomicExch(int* p, int value) { return std::exchange(*p, value); }
int atomicAdd(int* p, int value) { int old = *p; *p += value; return old; }
#define EGGPU_SSSP_EPOCH_HOST_TEST
#include "gpu_easygraph/functions/partitioned/sssp_frontier_epoch.h"

using namespace gpu_easygraph::partitioned;
using namespace gpu_easygraph::runtime;
using Step = std::pair<int, int>;
using Graph = std::vector<std::vector<Step>>;
constexpr int inf = std::numeric_limits<int>::max();

std::vector<int> dijkstra(const Graph& g, int src) {
    std::vector<int> d(g.size(), inf);
    d[src] = 0;
    std::priority_queue<Step, std::vector<Step>, std::greater<Step>> heap;
    heap.emplace(0, src);
    while (!heap.empty()) {
        auto [du,u] = heap.top();
        heap.pop();
        if (du != d[u]) continue;
        for (auto [v,w] : g[u]) if (du+w < d[v]) {
            d[v] = du+w;
            heap.emplace(d[v],v);
        }
    }
    return d;
}

// Shuffle the successful relaxations into arbitrary local and incoming
// orders. A future claim can race an improvement into the current bucket.
int check(const Graph& g, int src, std::mt19937& rng) {
    const int n = static_cast<int>(g.size());
    std::vector<int> d(n,inf), current{src}, future(n), flags(n), claims(n), next(n);
    int size = 0, discarded = 0;
    d[src] = 0;
    SsspFrontierEpoch epoch;
    epoch.value = INT_MAX-1;
    for (int b=0; !current.empty(); ++b) {
        assert(b < n);
        while (!current.empty()) {
            if (epoch.advance()) std::fill(flags.begin(),flags.end(),0);
            std::vector<Step> sends;
            for (int u : current) {
                assert(d[u]/16 == b);
                for (auto [v,w] : g[u]) sends.emplace_back(v,d[u]+w);
            }
            std::shuffle(sends.begin(),sends.end(),rng);
            int count = 0;
            SsspNextFrontier dest(next.data(), &count, epoch.value);
            dest.future = future.data();
            dest.future_count = &size;
            dest.claimed = claims.data();
            assert(dest.valid_future());
            for (auto [v,cost] : sends) if (cost < d[v]) {
                d[v] = cost;
                assert(cost/16 == b || cost/16 == b+1);
                enqueue_sssp_improvement<true>(v, cost/16 == b, flags.data(), dest);
                assert(size <= n && count <= n);
            }
            current.assign(next.begin(),next.begin()+count);
        }
        for (int i=0; i<size; ++i) {
            const int v = future[i];
            if (d[v]/16 == b+1) current.push_back(v);
            else {assert(d[v]/16 == b);++discarded;}
        }
        size = 0;
    }
    assert(d == dijkstra(g,src));
    return discarded;
}

int main() {
    constexpr auto cap = UINT64_C(1)<<49;
    assert(sssp_two_bucket_eligible(cap,16,0,true,16));
    assert(sssp_two_bucket_eligible(1,0,0,true,16));
    assert(!sssp_two_bucket_eligible(0,0,0,true,16));
    assert(!sssp_two_bucket_eligible(cap+1,16,0,true,16));
    assert(!sssp_two_bucket_eligible(4,15.5,0,true,16));
    assert(!sssp_two_bucket_eligible(4,16,1,true,16));
    assert(!sssp_two_bucket_eligible(4,16,0,false,16));
    assert(!sssp_two_bucket_eligible(4,17,0,true,16));
    assert(!sssp_two_bucket_eligible(4,8,0,true,8));
    std::mt19937 rng(0xcab62);
    assert(check({{{1,16},{2,0}}, {}, {{1,0}}},0,rng)==1);
    for (int i=0;i<512;++i) {
        const int n = 1+rng()%96;
        Graph g(n);
        for (int u=0;u<n;++u) {
            if (u+1<n && i%3) g[u].emplace_back(u+1,i%2 ? 16 : 0);
            for (int j=0;j<i%11;++j) g[u].emplace_back(rng()%n,rng()%17);
        }
        check(g,rng()%n,rng);
    }
}
"""
