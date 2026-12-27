"""Derived weights retain a stable digest and device-safe version identity."""

import hashlib
import os
import shutil
import struct
import subprocess
import sys

from pathlib import Path

import pytest


CHECK = r"""
#include "egmgpu_weight_digest.h"
#include "egmgpu_partition_loader.h"
#include "partitioned_sssp_plan.h"
#include <cmath>
#include <cstring>
#include <iostream>
#include <type_traits>
#include <thread>

using namespace easygraph::egmgpu;
using namespace gpu_easygraph::runtime;
static_assert(!std::is_default_constructible<NativeWeightPatch>::value,
              "only the commit producer should seal a patch");
static_assert(!std::is_copy_constructible<NativeWeightPatch>::value,
              "no mutable copies of a signed patch");

void check(bool ok) {
    if (!ok) throw std::runtime_error("weight version invariant");
}

template<class F> void reject(F call) {
    try { call(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("unverified input was accepted");
}

void verify_difference(const WeightColumn& newer, const WeightColumn& older) {
    std::vector<int> pos;
    std::vector<double> val;
    const auto n = newer.size();
    const auto read = newer.differences(older, n, pos, val);
    check(read <= n && pos.size() == val.size());
    if (newer.base_id() == older.base_id())
        check(read <= (newer.overlay_bytes() + older.overlay_bytes()) / 12);
    const auto a = older.materialize(), b = newer.materialize();
    bool visited = false;
    const bool restored = newer.restore_overlay(
        [&](const double* base, const std::vector<int>& slots,
            const std::vector<double>& values) {
            check(!visited && slots.size() == values.size());
            check(slots.size() * 12 == newer.overlay_bytes());
            visited = true;
            std::vector<double> actual(base, base + n);
            for (std::size_t j = 0; j < slots.size(); ++j) {
                check(!j || slots[j - 1] < slots[j]);
                actual.at(slots[j]) = values[j];
            }
            check(std::memcmp(actual.data(), b.data(), n * sizeof(double)) == 0);
            return true;
        });
    check(visited == newer.sparse() && restored == visited);
    std::size_t next = 0;
    for (std::size_t i=0; i<n; ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(double)) == 0) continue;
        check(next < pos.size() && pos[next] == static_cast<int>(i));
        check(std::memcmp(&val[next], &b[i], sizeof(double)) == 0);
        ++next;
    }
    check(next == pos.size());
    if (next) {
        std::vector<int> short_pos;
        std::vector<double> short_val;
        newer.differences(older, next / 2, short_pos, short_val);
        check(short_pos.size() == next / 2 + 1 && short_val.size() == short_pos.size());
    }
}

int main() {
    {
        // Finish the last batch first, while the source handle is being
        // edited. Only the original bytes may contribute to this root.
        ImmutableHostArray<int> x(std::vector<int>((2U << 20) + 3, 17));
        x.set(262144, 11);
        x.set(1048576, 23);
        IncomingIndexDigest indices(x);
        check(indices.batches() == 3);
        indices.scan(2);
        x.set(0, 77);
        bool incomplete = false;
        try { indices.index_root(); }
        catch (const std::logic_error&) { incomplete = true; }
        check(incomplete);
        std::thread other([&] { indices.scan(1); });
        indices.scan(0);
        other.join();
        std::cout << indices.index_root() << "\n";

        ImmutableHostArray<double> weights(std::vector<double>((1U << 20) + 7, 1.25));
        weights.set(524288, -0.0);
        const auto original = weights;
        IncomingWeightDigest tree(weights);
        check(tree.batches() == 3);
        tree.scan(0);
        weights.set(524288, 3.5);
        WeightBlockIndex parallel, reference;
        incomplete = false;
        try { parallel.finish(std::move(tree)); }
        catch (const std::logic_error&) { incomplete = true; }
        check(incomplete && !parallel.enabled());
        std::thread tail([&] { tree.scan(2); });
        tree.scan(1);
        tail.join();
        check(parallel.finish(std::move(tree)) == reference.build(original));
        check(parallel.scanned() == original.payload_bytes());
        check(parallel.refresh(weights, {524288}) == reference.build(weights));
        check(parallel.scanned() == 4096);
        // Exercise an incomplete page, a declined request and CPU/GPU
        // boundaries without requiring a CUDA driver for this test.
        for (const auto n : {0U, 1U, 511U, 512U, 513U, 1536U, 4097U, 131077U}) {
            std::vector<double> data(n);
            for (std::size_t i = 0; i < n; ++i) data[i] = i * 0.125;
            const ImmutableHostArray<double> input(data);
            IncomingWeightDigest batched(input), flat(input);
            check(!batched.scan_pages([](const void*, std::size_t, void*) { return false; }));
            const auto accelerated = batched.scan_pages([&](const void* src, std::size_t count, void* dest) {
                check(count == n / 512);
                for (std::size_t i = 0; i < count; ++i) {
                    Sha256 digest;
                    digest.update(static_cast<const unsigned char*>(src) + 4096 * i, 4096);
                    const auto page = digest.final_bytes();
                    std::memcpy(static_cast<unsigned char*>(dest) + 32 * i, page.data(), page.size());
                }
                return true;
            });
            check(accelerated == (n >= 512));
            for (std::size_t i = 0; i < flat.batches(); ++i) {
                flat.scan(i);
                if (!accelerated) batched.scan(i);
            }
            WeightBlockIndex lhs, rhs;
            check(lhs.finish(std::move(batched)) == rhs.finish(std::move(flat)));
        }
    }
    {
        // Empty arrays, a comparison across block boundaries and a dense
        // rewrite must all behave like a flat bit-for-bit difference.
        WeightColumn x(std::vector<double>(16401, 4.0));
        auto y = x.deep_clone();
        x.apply({23,8191,8192,16390}, {17.,0.,-0.,3.}, true);
        y.apply({23,8191,8200}, {17.,-0.,3.}, true);
        verify_difference(x, y);
        verify_difference(y, x);
        verify_difference(x, x);
        verify_difference(WeightColumn(), WeightColumn());
        std::vector<int> pos;
        std::vector<double> val;
        reject([&]{x.differences(WeightColumn(), 1, pos, val);});
        verify_difference(x, WeightColumn(std::vector<double>(16401, 1.0)));
    }
    for (int n : {0, 1, 511, 512, 513, 1024, 1025, 400001}) {
        std::vector<double> v(n);
        for (int i=0; i<n; ++i) v[i] = (i%97)*0.25;
        ImmutableHostArray<double> x(std::move(v));
        WeightBlockIndex base;
        const auto initial = base.build(x);
        std::cout << n << " " << initial << " ";
        check(base.scanned() == x.payload_bytes());
        check(base.resident() == 32*((n+511)/512));
        std::vector<int> positions;
        auto y = x;
        if (n) {
            y.set(0, -0.);
            y.set(n-1, 7.);
            positions = {n-1,0,n-1};
        }
        auto changed = base;
        const auto next = changed.refresh(y, positions);
        WeightBlockIndex ref;
        check(next == ref.build(y));
        check(changed.scanned() <= 8192);
        check(base.refresh(x, {}) == initial);
        reject([&]{ changed.refresh(y, {-1}); });
        reject([&]{ changed.refresh(y, {n}); });
        reject([&]{ changed.refresh(ImmutableHostArray<double>(std::vector<double>(n+1)), {}); });
        check(changed.refresh(y, {}) == next);
        check(changed.refresh(x,positions)==initial);
        std::cout << next << "\n";
    }

    // A packet always describes only the newest version. Hash all absolute
    // replacements since the last dense base, including other dirty blocks.
    {
        const int m = 100003;
        std::vector<double> raw(m);
        for (int i = 0; i < m; ++i)
            raw[i] = i % 11 == 0 ? 1.e16 : 0.25 * (i % 97);
        WeightColumn col(raw);
        auto check_row = [&](int a, int b) {
            double want = 0.0;
            for (int j = a; j < b; ++j) want += raw[j];
            const auto got = col.sum_range(a, b);
            check(!std::memcmp(&got, &want, sizeof(double)));
        };
        check_row(0, m);
        check_row(m, m);
        reject([&]{ col.sum_range(2, 1); });
        reject([&]{ col.sum_range(0, m + 1); });
        WeightColumn huge(std::vector<double>(256, std::numeric_limits<double>::max()));
        check(std::isinf(huge.sum_range(0, 256)));

        WeightBlockIndex idx, oracle;
        const auto root = idx.build(col.dense());
        const auto origin = col;
        const auto initial = idx;
        auto apply = [&](int i, double v, bool sparse, bool encode) {
            raw[i] = v;
            col.apply({i}, {v}, sparse);
            auto key = idx.refresh_committed(col, {i}, encode);
            if (idx.encoded()) {
                std::uint64_t bytes = 0;
                check(key == col.overlay_identity<Sha256>(root, bytes));
                check(bytes == idx.encoded() && !idx.scanned());
            } else {
                check(key == oracle.build(ImmutableHostArray<double>(raw)));
            }
            check_row(0, m);
            check_row(0, i);
            check_row(i, i+1);
            check_row(i+1, m);
            return key;
        };
        const auto first = apply(m-1, 0., true, true);
        check(idx.encoded() > 0);
        const auto reader = col;
        auto reader_idx = idx;
        const auto second = apply(512, 99., true, true);
        check(second != first && idx.encoded());
        check(apply(512, origin[512], true, true) == first);
        check(apply(m-1, origin[m-1], true, true) == root);
        check(!idx.encoded() && !idx.scanned());
        check(apply(1, 23., true, true) != root);
        apply(m-3, 5., true, false);
        check(idx.scanned() == col.payload_bytes());
        apply(7919, 103., true, true);
        apply(2, 101., false, false);
        reject([&]{ idx.refresh_committed(col, {-1}, true); });
        reject([&]{ idx.refresh_committed(col, {m}, true); });
        check(reader[m-1] == 0.0 && reader[512] == origin[512]);
        check(reader_idx.refresh_committed(reader, {}, true) == first);
        reader_idx.mark_reuse();
        check(!reader_idx.encoded() && !reader_idx.scanned());
        auto dense = reader;
        dense.apply({0}, {17.}, false);
        check(reader_idx.refresh_committed(dense, {0}, true) == oracle.build(dense.dense()));
        check(reader_idx.scanned() == dense.payload_bytes());
        const auto next_anchor = oracle.build(dense.dense());
        dense.apply({173}, {318.}, true);
        auto key = reader_idx.refresh_committed(dense, {173}, true);
        std::uint64_t bytes = 0;
        check(key == dense.overlay_identity<Sha256>(next_anchor, bytes));
        check(bytes == reader_idx.encoded() && bytes > 0);
        auto fork = initial;
        auto cousin = origin;
        cousin.apply({512, m-1}, {99., 0.}, true);
        check(fork.refresh_committed(cousin, {512, m-1}, true) == second);
        check(origin[m-1] != 0.0 && !origin.sparse() && !initial.encoded());
    }

    // Repeated writes to old positions, signed zeros, changes in the same
    // digest extent, dense rebasing, and exact snapshots after each update.
    const std::size_t n = 4099;
    std::vector<double> dense(n);
    WeightColumn column;
    column = dense;
    WeightBlockIndex digest;
    const auto empty_root = digest.build(column.dense());
    check(column.apply({0}, {-0.0}, true) == 0 && column.sparse());
    check(digest.refresh(column, {0}) != empty_root);
    const auto frozen = column;
    check(column.apply({0}, {0.0}, true) == 0 && !column.sparse());
    check(digest.refresh(column, {0}) == empty_root);
    check(std::signbit(frozen[0]) && !std::signbit(column[0]));
    reject([&]{ column.apply({7, 7}, {4., 2.}, true); });
    reject([&]{ column.apply({7, -1}, {4., 2.}, false); });
    reject([&]{ column.apply({int(n)}, {4.}, true); });
    reject([&]{ column.apply({7}, {}, true); });
    check(!column.sparse() && column.view() == dense);
    int remapped = 0;
    for (int k = 1; k <= 120; ++k) {
        const auto parent = column;
        const auto before = dense;
        std::vector<int> positions{4098, 512, 511, 0, 10 + (k * 1637) % 420};
        std::vector<double> values{double(k), -0.0, 2.75, k % 3 ? -0.0 : 0.0, 3.25 + k};
        for (std::size_t i=0; i<positions.size(); ++i) dense[positions[i]] = values[i];
        const auto bytes = column.apply(positions, values, k != 90);
        if (bytes) { ++remapped; check(bytes == column.payload_bytes() && !column.sparse()); }
        if (k == 90) check(bytes != 0);
        check(column.overlay_bytes() <= (n/64) * (sizeof(int) + sizeof(double)));
        verify_difference(column, parent);
        verify_difference(parent, column);
        verify_difference(column, frozen);
        const auto key = digest.refresh(column, positions);
        WeightBlockIndex oracle;
        check(key == oracle.build(ImmutableHostArray<double>(dense)));
        check(std::memcmp(parent.materialize().data(), before.data(), parent.payload_bytes()) == 0);
        check(std::memcmp(column.materialize().data(), dense.data(), column.payload_bytes()) == 0);
        for (std::size_t i=0; i<n; ++i)
            check(std::memcmp(&column[i], &dense[i], sizeof(double)) == 0);
        double span[5];
        column.copy_range(510, 5, span);
        check(std::memcmp(span, dense.data()+510, sizeof(span)) == 0);
        reject([&]{ column.copy_range(n-1, 2, span); });
    }
    check(remapped == 2 && column.sparse());
    check(column.apply(std::vector<int>(0), {}, true) == 0);
    std::vector<int> batch;
    for (int i=0; i<100; ++i) batch.push_back(400-i);
    check(column.apply(batch, std::vector<double>(batch.size(), 8.), true) == n*8);
    check(!column.sparse() && column.view()[350] == 8. && column.view()[511] == 2.75);

    SsspHostPartition a;
    a.partition_id = 0; a.device_id = 1; a.owned_vertex_count = 3;
    a.offsets = std::vector<int>{0,2,3,3};
    a.indices = std::vector<int>{1,2,2};
    a.owners = std::vector<int>{0,0,0};
    a.local_to_global = std::vector<std::uint64_t>{0,1,2};
    a.weights = std::vector<double>{2,12,4};
    auto base = build_partitioned_sssp_plan({a},3);
    SsspNativeWeightDelta d;
    d.positions={1}; d.values={0.25};
    auto change = rebuild_sssp_f64_from_native_delta(base,{d});
    check(change.weight_delta_rescan_required && change.weight_validation_edges==3);
    check(!change.wire_integer_bound_certified && change.noninteger_weight_count==1);
    check(change.committed_weight_bytes_shared==0);
    check(!change.partitions[0].weights.shares_with(a.weights));
    check(partitioned_sssp_reference(base,0).at(2)==6);
    check(partitioned_sssp_reference(change,0).at(2)==.25);
    auto same = rebuild_sssp_f64_from_native_delta(base,{SsspNativeWeightDelta{}});
    check(same.partitions[0].weights.shares_with(a.weights));
    check(same.committed_weight_bytes_shared==3*sizeof(double));
    auto w=a.weights;
    w.set(2, 1);
    auto scan = rebuild_sssp_f64_from_storage(base,{w});
    check(scan.weight_validation_edges==3 && scan.partitions[0].weights.shares_with(w));
    w.set(2, -1);
    check(scan.partitions[0].weights[2]==1 && a.weights[2]==4);
    reject([&]{rebuild_sssp_f64_from_storage(base,{w});});
    d.positions={0,0};d.values={.25,1.5};
    reject([&]{rebuild_sssp_f64_from_native_delta(base,{d});});
    d.positions={0};d.values={-1};
    reject([&]{rebuild_sssp_f64_from_native_delta(base,{d});});
    d.positions={3};d.values={2};
    reject([&]{rebuild_sssp_f64_from_native_delta(base,{d});});
}
"""


def root(values):
    payload = struct.pack(f"={len(values)}d", *values)
    leaves = b"".join(
        hashlib.sha256(payload[i : i + 4096]).digest()
        for i in range(0, len(payload), 4096)
    )
    tag = b"EGGPU-PR-weights-f64-4096-v1"
    return hashlib.sha256(tag + len(payload).to_bytes(8, "little") + leaves).hexdigest()


def test_native_columns_and_producer_trust(tmp_path):
    base = next(
        (
            p
            for p in Path(__file__).parents
            if (p / "gpu_easygraph/runtime/partitioned_sssp_plan.cpp").is_file()
        ),
        None,
    )
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if base is None or not compiler or sys.platform == "win32":
        pytest.skip("needs a Unix C++ compiler and source tree")
    cpp = base / "cpp_easygraph/runtime"
    gpu = base / "gpu_easygraph/runtime"
    test = tmp_path / "check.cpp"
    runner = tmp_path / "check"
    test.write_text(CHECK)
    subprocess.run(
        [
            compiler,
            "-std=c++11",
            "-O1",
            "-pthread",
            "-I",
            str(cpp),
            "-I",
            str(gpu),
            str(test),
            str(cpp / "egmgpu_sha256.cpp"),
            str(gpu / "partitioned_sssp_plan.cpp"),
            "-o",
            str(runner),
        ],
        check=True,
    )
    rows = subprocess.check_output([str(runner)], text=True).splitlines()
    assert len(rows) == 9
    raw = bytearray(struct.pack("=i", 17) * ((2 << 20) + 3))
    struct.pack_into("=i", raw, 1 << 20, 11)
    struct.pack_into("=i", raw, 4 << 20, 23)
    block = 4096
    ordered = b"".join(
        hashlib.sha256(raw[i : i + block]).digest() for i in range(0, len(raw), block)
    )
    key = b"EGGPU-PR-indices-i32-4096-v1" + len(raw).to_bytes(8, "little") + ordered
    assert rows[0] == hashlib.sha256(key).hexdigest()
    for line in rows[1:]:
        raw, initial, changed = line.split()
        values = [(i % 97) * 0.25 for i in range(int(raw))]
        assert initial == root(values)
        if values:
            values[0] = -0.0
            values[-1] = 7.0
        assert changed == root(values)
