"""Run the host loader, SSSP plan and transfer cache without a CUDA runtime."""

import hashlib
import json
import os
import shutil
import subprocess
import sys

from pathlib import Path

import numpy as np
import pytest

from easygraph.egmgpu_control.partition_manifest import ManifestContentError
from easygraph.egmgpu_control.partition_manifest import _file_document
from easygraph.egmgpu_control.partition_manifest import build_tiny_partition_fixture
from easygraph.egmgpu_control.partition_manifest import load_partition_manifest
from easygraph.egmgpu_control.partition_manifest import write_array_stream
from easygraph.gpu._manifest_signatures import sign
from easygraph.gpu.io import write_partitioned_graph


_HOST = r"""
#include "egmgpu_partition_loader.h"
#include "egmgpu_sha256.h"
#include "egmgpu_weight_transfer_cache.h"
#include "partitioned_sssp_plan.h"
#include <algorithm>
#include <cassert>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#ifdef __SSE2__
#include <immintrin.h>
#endif

using namespace easygraph::egmgpu;
using namespace gpu_easygraph::runtime;

void flush_denormals() {
#ifdef FE_DFL_DISABLE_DENORMS_ENV
    assert(std::fesetenv(FE_DFL_DISABLE_DENORMS_ENV) == 0);
#elif defined(__SSE2__)
    _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
#endif
}

// The Python oracle supplies the full rebuilt column digest and signatures.
std::pair<std::string, std::string> signer(const MultiPartitionGraph& graph) {
    std::string digest, weight, view;
    std::cin >> digest >> weight >> view;
    assert(graph.partitions()[0].weights_sha256 == digest);
    return std::make_pair(weight, view);
}

std::vector<SsspHostPartition> host_partitions(const MultiPartitionGraph& graph) {
    std::vector<SsspHostPartition> parts(graph.partitions().size());
    for (const auto& p : graph.partitions()) {
        auto& row = parts.at(p.partition_id);
        row.partition_id = p.partition_id;
        row.device_id = p.device_id;
        row.owned_vertex_count = p.owned_vertex_count;
        row.offsets = p.offsets;
        row.indices = p.indices;
        row.weights = p.weights_float64;
        row.local_to_global = p.local_to_global;
        row.owners = p.owners;
    }
    return parts;
}

void check_sssp(const std::shared_ptr<MultiPartitionGraph>& base) {
    const auto parent = build_partitioned_sssp_plan(host_partitions(*base), 4);
    assert(parent.wire_distance_bound == 0. && partitioned_sssp_reference(parent, 0)[3] == 0.);
    const double tiny = std::numeric_limits<double>::denorm_min();
    flush_denormals();
    const auto child = MultiPartitionGraph::commit_absolute_weights(
        base, "positive", {{0, 0, tiny}}, signer);
    assert(!child->certified_byte_weights());
    const auto& patch = child->partitions()[0].native_weight_patch;
    assert(patch);
    std::vector<SsspNativeWeightDelta> delta(2);
    delta[0] = {patch->base_weight_sha256, patch->target_weight_sha256,
                patch->positions, patch->values, patch};
    const auto updated = rebuild_sssp_f64_from_native_delta(parent, delta);
    assert(updated.weight_delta_certification_used && !updated.weight_validation_edges);
    const auto parts = host_partitions(*child);
    const auto rebuilt = build_partitioned_sssp_plan(parts, 4);
    for (const auto* plan : {&updated, &rebuilt}) {
        assert(plan->noninteger_weight_count == 1 && plan->maximum_weight_count == 1);
        assert(!std::memcmp(&plan->maximum_integer_weight, &tiny, sizeof(double)));
        assert(!plan->wire_integer_bound_certified && std::isinf(plan->wire_distance_bound));
        const auto distances = partitioned_sssp_reference(*plan, 0);
        for (int v : {2, 3}) assert(!std::memcmp(&distances[v], &tiny, sizeof(double)));
    }
    try {
        build_partitioned_sssp_plan(parts, 4, SsspWeightEncoding::U8Exact);
        assert(false);
    } catch (const std::invalid_argument&) {}
#if defined(FE_DFL_DISABLE_DENORMS_ENV) || defined(__SSE2_MATH__)
    volatile double input = tiny;
    assert(input == 0.);
#endif
}

void check_cache() {
    using Status = WeightTransferCache::Status;
    WeightTransferCache cache;
    const std::size_t n = 1U << 20;
    cache.reset(n / 2);
    for (double first : {9., 10.}) {
        std::vector<double> values(n, 19. - first);
        std::fill_n(values.begin(), n / 2, first);
        std::swap(values[n / 2 - 2], values[n / 2 + 1]);
        WeightColumn column(values);
        assert(cache.lookup(column).status == Status::First && !cache.used());
        for (auto status : {Status::Encoded, Status::Hit}) {
            const auto page = cache.lookup(column);
            assert(page.status == status && page.bytes == n / 2 && page.origin >= 0);
            assert(cache.used() == page.bytes);
            for (std::size_t i = 0; i < n; ++i) {
                const double value = page.origin + ((page.data[i/2] >> (4*(i%2))) & 15);
                assert(!std::memcmp(&value, &values[i], sizeof(double)));
            }
        }
        column.set(n - 1, -0.);
        assert(cache.lookup(column).status == Status::First);
        assert(cache.lookup(column).status == Status::Invalid && !cache.used());
    }
    // A late, unpaired value can make the actual range too wide.
    WeightColumn wide(std::vector<double>(n - 1, 25.));
    wide.set(n - 2, 9.);
    assert(cache.lookup(wide).status == Status::First);
    assert(cache.lookup(wide).status == Status::Skip && !cache.used());
    cache.reset(wide.size());
    assert(cache.lookup(wide).status == Status::First);
    const auto page = cache.lookup(wide);
    assert(page.status == Status::Encoded && page.origin < 0 && page.bytes == wide.size());
    assert(page.data[0] == 25 && page.data[n - 2] == 9);

    // A cold FP64 transfer and the paired cache share the original byte base.
    cache.reset(n / 2);
    std::vector<std::uint8_t> codes(n, 9);
    std::fill_n(codes.begin(), n / 2, 10);
    const auto base = WeightColumn::from_bytes(std::move(codes));
    auto changed = base;
    changed.apply({0, int(n / 2), int(n - 1)},
                  {std::numeric_limits<double>::denorm_min(), -0., 300.25}, true);
    assert(cache.lookup(base).status == Status::First && !cache.used());
    for (bool base_only : {true, false}) {
        const auto expected = (base_only ? base : changed).materialize();
        std::size_t sent = 0;
        visit_byte_weight_chunks(changed, base_only,
            [&](std::size_t i, const double* values, std::size_t count) {
                assert(i == sent && count < n && i + count <= n);
                assert(!std::memcmp(values, expected.data() + i, count * sizeof(double)));
                sent += count;
            });
        assert(sent == n && base.capacity_bytes() == n);
    }
    const auto paired = cache.lookup(changed);
    assert(paired.status == Status::Encoded && paired.bytes == n / 2);
    for (std::size_t i = 0; i < n; ++i)
        assert(paired.origin + ((paired.data[i/2] >> (4*(i%2))) & 15) == base[i]);
    assert(cache.lookup(base).status == Status::Hit && base.capacity_bytes() == n);

    // Widening the second column would evict the still-live first one.
    for (double first : {9., 10.}) {
        cache.reset(n);
        WeightColumn a(std::vector<double>(n, 7.));
        std::vector<double> values(n, 19. - first);
        std::fill_n(values.begin(), n / 2, first);
        WeightColumn b(std::move(values));
        for (const auto* column : {&a, &b}) {
            assert(cache.lookup(*column).status == Status::First);
            const auto encoded = cache.lookup(*column);
            assert(encoded.status == Status::Encoded && encoded.bytes == n / 2);
        }
        assert(cache.used() == n && cache.lookup(a).status == Status::Hit);
    }
}

void check_commit(const std::shared_ptr<MultiPartitionGraph>& base) {
    assert(!Sha256::accelerated());
    const auto& weights = base->partitions()[0].weights_float64;
    const auto& profile = base->import_profile().partitions[0].arrays.back();
    assert(weights.packed() && weights.capacity_bytes() == weights.size());
    assert(profile.bytes_read == weights.size() && profile.bytes_hashed == 8 * weights.size());
    assert(base->certified_byte_weights());
    for (std::size_t i = 0; i < weights.size(); ++i) assert(weights[i] == i % 256);

    using Status = WeightTransferCache::Status;
    WeightTransferCache cache;
    cache.reset(weights.size());
    assert(cache.lookup(weights).status == Status::First && !cache.used());
    const auto page = cache.lookup(weights);
    assert(page.status == Status::Encoded && page.bytes == weights.size());
    assert(!std::memcmp(page.data, weights.byte_base(), page.bytes));
    assert(weights.capacity_bytes() == weights.size());

    const double tiny = std::numeric_limits<double>::denorm_min();
    for (bool flush : {false, true}) {
        if (flush) flush_denormals();
#if defined(FE_DFL_DISABLE_DENORMS_ENV) || defined(__SSE2_MATH__)
        volatile double input = tiny;
        assert((input == 0.) == flush);
#endif
        auto positive = MultiPartitionGraph::commit_absolute_weights(
            base, "positive", {{0, 0, tiny}}, signer);
        auto zero = MultiPartitionGraph::commit_absolute_weights(
            base, "zero", {{0, 0, -0.}}, signer);
        assert(!positive->certified_byte_weights() && zero->certified_byte_weights());
        // Exercise the large-column scan with a fractional overlay and an unchanged maximum.
        const auto plan = build_partitioned_sssp_plan(host_partitions(*positive), base->vertex_count());
        assert(plan.noninteger_weight_count == 1 && plan.maximum_integer_weight == 255.);
        assert(!plan.wire_integer_bound_certified);
        for (auto parent : {base, positive}) {
            try {
                MultiPartitionGraph::commit_absolute_weights(parent, "bad", {{0, 0, -tiny}}, signer);
                assert(false);
            } catch (const std::invalid_argument&) {}
        }
        assert(std::fesetenv(FE_DFL_ENV) == 0);
        const auto& w = positive->partitions()[0].weights_float64;
        const auto sum = w.sum_range(0, positive->partitions()[0].offsets[1]);
        assert(!std::memcmp(&sum, &tiny, sizeof(double)));
        assert(!std::memcmp(&w[0], &tiny, sizeof(double)));
        const double minus_zero = -0.;
        assert(!std::memcmp(&zero->partitions()[0].weights_float64[0], &minus_zero, sizeof(double)));
        assert(weights[0] == 0. && weights.capacity_bytes() == weights.size());
    }
}

int main(int argc, char** argv) {
    if (argc == 1) { check_cache(); return 0; }
    MultiPartitionLoadSpec s;
    s.manifest_validated = s.directed = true;
    s.view_orientation = "outgoing";
    s.import_policy = argv[1];
    s.session_admission = s.import_policy == "full";
    std::cin >> s.graph_id >> s.generation >> s.vertex_count >> s.adjacency_count >> s.ownership_encoding
             >> s.topology_signature >> s.view_signature >> s.weighted;
    s.edge_count = s.adjacency_count;
    if (s.weighted) std::cin >> s.weight_key >> s.weight_signature;
    std::size_t count = 0;
    std::cin >> count;
    s.partitions.resize(count);
    for (auto& p : s.partitions) {
        p.ownership_encoding = s.ownership_encoding;
        p.has_vertex_range = s.ownership_encoding == "range";
        std::cin >> p.partition_id >> p.device_id >> p.owned_vertex_count >> p.halo_vertex_count
                 >> p.adjacency_count >> p.cut_edge_count >> p.vertex_begin >> p.vertex_end
                 >> p.offsets_path >> p.offsets_sha256 >> p.indices_path >> p.indices_sha256
                 >> p.local_to_global_path >> p.local_to_global_sha256 >> p.owners_path >> p.owners_sha256;
        if (!p.has_vertex_range) std::cin >> p.owned_global_ids_path >> p.owned_global_ids_sha256;
        if (s.weighted) {
            p.weight_type = PartitionWeightType::kFloat64;
            std::cin >> p.weights_path >> p.weights_sha256 >> p.byte_weights;
        }
    }
    assert(std::cin);
    try {
        auto graph = load_multi_partition_graph(s);
        if (s.weighted && count == 2) check_sssp(graph);
        else if (s.weighted) check_commit(graph);
    } catch (const std::exception& error) {
        std::cout << error.what();
        return 1;
    }
}
"""


@pytest.fixture(scope="module")
def host(tmp_path_factory):
    runtime = Path("cpp_easygraph/runtime")
    plans = Path("gpu_easygraph/runtime")
    sources = (
        runtime / "egmgpu_partition_loader.cpp",
        runtime / "egmgpu_sha256.cpp",
        plans / "partitioned_sssp_plan.cpp",
    )
    root = next(
        (
            p
            for p in Path(__file__).resolve().parents
            if all((p / src).is_file() for src in sources)
        ),
        None,
    )
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if root is None or compiler is None or sys.platform == "win32":
        pytest.skip("needs a source checkout and a Unix C++ compiler")
    folder = tmp_path_factory.mktemp("datatypes")
    exe = folder / "host"
    subprocess.run(
        [
            compiler,
            "-std=c++11",
            "-O2",
            "-pthread",
            "-DEGGPU_SHA256_PORTABLE",
            "-I",
            root / runtime,
            "-I",
            root / plans,
            *(root / src for src in sources),
            "-x",
            "c++",
            "-",
            "-o",
            exe,
        ],
        cwd=folder,
        input=_HOST,
        text=True,
        check=True,
        timeout=120,
    )
    return exe


def _load(host, path, policy="full", expected=()):
    m = load_partition_manifest(path, verify_checksums=False, validate_arrays=False)
    fields = [
        m.graph_id,
        m.generation,
        m.vertex_count,
        m.adjacency_count,
        m.ownership_encoding,
        m.topology_sha256,
        m.view_signature,
        int(m.weighted),
    ]
    if m.weighted:
        fields.extend([m.weight_key, m.weight_sha256])
    fields.append(len(m.partitions))
    for p in m.partitions:
        fields.extend(
            [
                p.partition_id,
                p.device_id,
                p.owned_vertex_count,
                p.halo_vertex_count,
                p.adjacency_count,
                p.cut_edge_count,
                p.vertex_begin or 0,
                p.vertex_end or 0,
            ]
        )
        for array in (
            p.offsets,
            p.indices,
            p.local_to_global,
            p.owners,
            p.owned_global_ids,
            p.weights,
        ):
            if array is not None:
                fields.extend([array.relative_path, array.sha256])
        if p.weights:
            fields.append(int(p.weights.storage_dtype == "uint8"))
    return subprocess.run(
        [host, policy],
        cwd=m.root,
        input=" ".join(map(str, [*fields, *expected])),
        text=True,
        stdout=subprocess.PIPE,
        timeout=30,
    )


def test_pair_cache_prefix_order(host):
    subprocess.run([host], cwd=host.parent, check=True, timeout=30)


def test_subnormal_cross_partition_distance(host, tmp_path):
    path = write_partitioned_graph(
        4,
        [(0, 2), (1, 0), (2, 3), (3, 2)],
        tmp_path / "zero",
        devices=(0, 1),
        weights=np.zeros(4),
    )
    doc = json.loads(path.read_text())
    item = doc["partitions"][0]["files"]["weights"]
    item["sha256"] = hashlib.sha256(np.array([1, 0], dtype="<u8")).hexdigest()
    result = _load(host, path, expected=[item["sha256"], *sign(doc)[1:]])
    assert result.returncode == 0, result.stdout


def test_portable_byte_file_and_exact_commits(host, tmp_path):
    n = 1024
    edges = np.empty((n * n + 1, 2), dtype="i4")
    edges[0] = (0, 1)
    edges[1:, 0] = np.repeat(np.arange(1, n + 1), n)
    edges[1:, 1] = np.tile(np.arange(n), n)
    costs = np.arange(len(edges), dtype="u1")
    path = write_partitioned_graph(
        n + 1, edges, tmp_path / "byte", weights=costs, weight_storage="uint8"
    )
    doc = json.loads(path.read_text())
    item = doc["partitions"][0]["files"]["weights"]
    expected = []
    rebuilt = costs.astype("<f8")
    for bits in (1, 1 << 63):
        rebuilt.view("<u8")[0] = bits
        item["sha256"] = hashlib.sha256(rebuilt).hexdigest()
        expected.extend([item["sha256"], *sign(doc)[1:]])
    result = _load(host, path, expected=expected * 2)
    assert result.returncode == 0, result.stdout
    with (path.parent / item["path"]).open("r+b") as stream:
        stream.seek(-1, 2)
        stream.write(b"\xff")
    bad = _load(host, path)
    assert bad.returncode == 1 and "SHA-256" in bad.stdout


@pytest.mark.parametrize("encoding, cuts", [("range", 2), ("explicit", 3)])
def test_signed_cut_count_must_match_indices(host, tmp_path, encoding, cuts):
    path = build_tiny_partition_fixture(
        tmp_path, ownership_encoding=encoding, weighted=False
    )
    doc = json.loads(path.read_text())
    assert doc["partitions"][0]["cut_edge_count"] == cuts
    ownership = dict(encoding=encoding)
    if encoding == "range":
        ownership.update(vertex_begin=6, vertex_end=6)
    empty = {}
    for name, spec in doc["partitions"][0]["files"].items():
        values = [0] if name == "offsets" else []
        empty[name] = _file_document(
            write_array_stream(tmp_path, name, spec["dtype"], values)
        )
    doc["partitions"].append(
        dict(
            partition_id=2,
            device_id=2,
            ownership=ownership,
            owned_vertex_count=0,
            halo_vertex_count=0,
            adjacency_count=0,
            cut_edge_count=0,
            files=empty,
        )
    )
    for declared in (cuts, 0, cuts + 1):
        doc["partitions"][0]["cut_edge_count"] = declared
        doc["graph"]["topology_sha256"], _, doc["view"]["signature"] = sign(doc)
        path.write_text(json.dumps(doc))
        if declared == cuts:
            load_partition_manifest(path)
        else:
            with pytest.raises(ManifestContentError, match="cut edges"):
                load_partition_manifest(path)
        for policy in ("full", "structural"):
            result = _load(host, path, policy)
            if declared == cuts:
                assert result.returncode == 0, result.stdout
            else:
                assert result.returncode == 1 and "cut-edge count" in result.stdout


def test_two_cuts_to_one_halo_still_check_endpoint_bounds(host, tmp_path):
    path = write_partitioned_graph(
        4, [(0, 2), (1, 2), (2, 3)], tmp_path / "shared", devices=(0, 1)
    )
    assert _load(host, path).returncode == 0
    doc = json.loads(path.read_text())
    part = doc["partitions"][0]
    assert (part["cut_edge_count"], part["halo_vertex_count"]) == (2, 1)
    part["files"]["indices"] = _file_document(
        write_array_stream(path.parent, "bad.indices", "int32", [2, 3])
    )
    doc["graph"]["topology_sha256"], _, doc["view"]["signature"] = sign(doc)
    path.write_text(json.dumps(doc))
    result = _load(host, path)
    assert result.returncode == 1 and "local index is out of range" in result.stdout
