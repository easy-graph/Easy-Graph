"""CPU-only failure cases for the GPU measurement scripts."""

import hashlib
import json
import os
import subprocess
import sys

from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.gpu import build
from scripts.gpu import qualify


def test_physical_selection_preserves_visibility_and_partition_order(
    monkeypatch, tmp_path
):
    from scripts.gpu.qualification_inputs import canonical
    from scripts.gpu.qualification_inputs import manifest

    import easygraph as eg

    from easygraph import _gpu_context

    # Simulate CUDA's enumeration without changing the process's actual mask.
    env = {}
    for module in (_gpu_context, qualify):
        monkeypatch.setattr(module, "os", SimpleNamespace(environ=env))
    uuids = ["00000000-0000-0000-0000-00000000000" + str(i) for i in range(2)]
    exposed = []

    def info():
        return SimpleNamespace(
            devices=[
                SimpleNamespace(id=i, uuid=uuids[d]) for i, d in enumerate(exposed)
            ]
        )

    def smi(argv, **kwargs):
        d = int(argv[2])
        return f"{d}, GPU-{uuids[d]}, Test, 8192, 0"

    monkeypatch.setattr(eg.gpu, "info", info)
    monkeypatch.setattr(qualify.subprocess, "check_output", smi)
    env["CUDA_VISIBLE_DEVICES"] = "1,0"
    exposed[:] = [1, 0]
    hardware = qualify.selected_hardware([0, 1], 2048, 10)
    devices = [row["logical_id"] for row in hardware]
    assert devices == [1, 0] and env["CUDA_VISIBLE_DEVICES"] == "1,0"
    graph = canonical(4, [(0, 3), (2, 1)], [7, 3])
    paths, positions = manifest(graph, tmp_path / "g", "g", 2, devices=devices)
    parts = json.loads(Path(paths["manifest"]).read_text())["partitions"]
    assert [(p["partition_id"], p["device_id"]) for p in parts] == [(0, 1), (1, 0)]
    assert positions == {0: (0, 0), 1: (1, 0)}

    env["CUDA_VISIBLE_DEVICES"] = "GPU-" + uuids[1]
    exposed[:] = [1]
    assert qualify.selected_hardware([1], 2048, 10)[0]["logical_id"] == 0
    with pytest.raises(RuntimeError, match="CUDA_VISIBLE_DEVICES"):
        qualify.selected_hardware([0], 2048, 10)
    for mask in ("", "-1"):
        env["CUDA_VISIBLE_DEVICES"] = mask
        with pytest.raises(RuntimeError, match="CUDA_VISIBLE_DEVICES"):
            qualify.selected_hardware([1], 2048, 10)
    exposed.clear()
    env.clear()
    with pytest.raises(RuntimeError, match="visible"):
        qualify.selected_hardware([0], 2048, 10)


@pytest.mark.parametrize(
    "fixture,expected",
    [
        ("mixed", [(7, 11), (7, 11)]),
        ("partial_halo", [(7, 11), (0, 0)]),
        ("no_halo", [(0, 0), (0, 0)]),
    ],
)
def test_two_device_halo_manifests(monkeypatch, tmp_path, fixture, expected):
    out = tmp_path / "prepared"
    monkeypatch.setattr(qualify, "ROOT", tmp_path / "source")
    monkeypatch.setattr(qualify, "os", SimpleNamespace(environ={}))
    monkeypatch.syspath_prepend(str(Path(qualify.__file__).parent))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "qualify",
            "--prepare-only",
            "--output",
            str(out),
            "--devices",
            "0,1",
            "--fixture",
            fixture,
        ],
    )
    qualify.main()
    # Steps of 1, 3 and 7 reach seven distinct remote vertices over eleven arcs.
    for graph in ("A0", "U"):
        parts = json.loads((out / graph / "manifest.json").read_text())["partitions"]
        assert [
            (p["halo_vertex_count"], p["cut_edge_count"]) for p in parts
        ] == expected


def test_reconfigured_build_requires_current_target(monkeypatch, tmp_path):
    dest = tmp_path / "build"
    native = dest / "native"
    reply = native / ".cmake/api/v1/reply"
    reply.mkdir(parents=True)
    target = "cpp_easygraph" + build.EXTENSION_SUFFIXES[0]
    (native / target).touch()  # Stale copy outside the configured output directory.
    (reply / "index-0.json").write_text(
        json.dumps({"reply": {"codemodel-v2": {"jsonFile": "model.json"}}})
    )
    (reply / "model.json").write_text(
        json.dumps(
            {
                "configurations": [
                    {"name": "Debug", "targets": []},
                    {
                        "name": "Release",
                        "targets": [
                            {"name": "cpp_easygraph", "jsonFile": "target.json"}
                        ],
                    },
                ]
            }
        )
    )
    cache = {}

    def cmake(argv, **kwargs):
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        for arg in argv:
            if arg.startswith("-D"):
                key, value = arg[2:].split("=", 1)
                cache[key] = value
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(build, "ROOT", tmp_path / "source")
    monkeypatch.setattr(build.subprocess, "run", cmake)
    external = tmp_path / "lib" / target
    external.parent.mkdir()
    external.write_bytes(b"current")
    (reply / "target.json").write_text(
        json.dumps({"nameOnDisk": target, "artifacts": [{"path": str(external)}]})
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build",
            "--build-dir",
            str(dest),
            f"--cmake-arg=-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={external.parent}",
        ],
    )
    build.main()
    receipt = json.loads(next(dest.glob("logs-*/receipt.json")).read_text())
    assert receipt["status"] == "PASS"
    assert receipt["outputs"] == {
        str(Path("..") / "lib" / target): hashlib.sha256(b"current").hexdigest()
    }

    (reply / "target.json").write_text(
        json.dumps({"nameOnDisk": target, "artifacts": [{"path": "Release/" + target}]})
    )
    for options, expected in [
        (["--cuda", "--nccl-include", "headers", "--nccl-library", "lib"], "ON"),
        (["--cuda"], "OFF"),
        (["--cuda", "--cmake-arg=-DEGMGPU_ENABLE_NCCL=ON"], "ON"),
        ([], "OFF"),
    ]:
        monkeypatch.setattr(sys, "argv", ["build", "--build-dir", str(dest), *options])
        with pytest.raises(RuntimeError, match="Missing cpp_easygraph output"):
            build.main()
        assert cache["EGMGPU_ENABLE_NCCL"] == expected
    (native / "Release").mkdir()
    (native / "Release" / target).touch()
    assert build.native_outputs(native) == ([native / "Release" / target], False)
    (reply / "target.json").write_text(
        json.dumps({"nameOnDisk": "other.so", "artifacts": [{"path": "other.so"}]})
    )
    (native / "other.so").touch()
    with pytest.raises(RuntimeError, match="cpp_easygraph"):
        build.native_outputs(native)


def test_component_labels_across_split_rows():
    from scipy.sparse import csgraph
    from scipy.sparse import csr_matrix
    from scripts.gpu.icde_checks import validate
    from scripts.gpu.reference_answers import component_labels

    graph = csr_matrix(
        (np.arange(8), ([1, 1, 1, 1, 1, 6, 7, 9], [0, 2, 3, 4, 5, 3, 6, 8])),
        shape=(12, 12),
    )
    count, ids = csgraph.connected_components(graph, directed=True, connection="weak")
    expected = [np.flatnonzero(ids == i)[0] for i in ids]
    groups, labels = component_labels(graph, chunk_arcs=2)
    assert groups == count
    np.testing.assert_array_equal(labels, expected)
    csr = graph.indptr, graph.indices, graph.data, 0
    assert validate("wcc", labels, *csr) == count
    # Two isolated vertices still have distinct leaders after a split row.
    labels[-1] = labels[-2]
    with pytest.raises(ValueError, match="minimum vertex"):
        validate("wcc", labels, *csr)


def test_optimized_mode_rejects_wrong_distances_and_missing_local_work():
    script = """
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock
import numpy as np
from scripts.gpu import gpu_scaling, verify_bfs_levels as bfs

def rejected(call):
    try:
        call()
    except AssertionError:
        return
    raise RuntimeError("accepted invalid measurement")

rejected(lambda: gpu_scaling.assert_equal({0: 0, 1: 7}, {0: 0, 1: 1}))
rejected(lambda: gpu_scaling.assert_equal([0.5], [0.75]))
bfs.eg = MagicMock()
query = bfs.eg.gpu.Session.native.return_value.__enter__.return_value.query
values = np.full(65541, np.inf)
values[:2] = [0, 1]
answers = [
    SimpleNamespace(values=values, backend_metrics=dict(
        bfs_gather_element_bytes=width, output_gather_bytes=values.size * width,
        reachable_vertex_count=2, iterations=2))
    for width in (1, 8, 1)
]
query.side_effect = answers
if len(bfs.check_gather((0,), 2)) != 3:
    raise RuntimeError("incomplete BFS gather check")
answers[0].backend_metrics["output_gather_bytes"] -= 1
query.reset_mock()
query.side_effect = answers
rejected(lambda: bfs.check_gather((0,), 2))
query.assert_called_once()
bfs.check = lambda devices, case: [dict(enabled=True, devices=devices, graph=case, batches=0)]
bfs.check_gather = lambda *args: []
sys.argv = ["verify_bfs_levels", "--require-local"]
rejected(bfs.main)
"""
    subprocess.run(
        [sys.executable, "-O", "-c", script],
        check=True,
        cwd=Path(__file__).resolve().parents[2],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
    )


def test_scaling_requires_actual_devices_and_complete_kernels(monkeypatch):
    from scripts.gpu import gpu_scaling as scaling

    row = dict(backend="default", operation="bfs", devices=())
    monkeypatch.setattr(scaling.eg.gpu, "last_execution", lambda: row)
    with pytest.raises(RuntimeError):
        scaling.execution("BFS", None)
    row.update(backend="cooperative", devices=(2, 0))
    assert scaling.execution("BFS", None) == row
    with pytest.raises(RuntimeError):
        scaling.execution("BFS", (0, 1))
    records = [(2, 1, 2), (0, 4, 5)]
    assert scaling.kernel_counts(records, (2, 0), "BFS") == {2: 1, 0: 1}
    for bad in ([], records[:1], records + [(1, 6, 7)], [(2, 1, 2), (0, 4, 0)]):
        with pytest.raises(RuntimeError):
            scaling.kernel_counts(bad, (2, 0), "BFS")


def test_idle_catalog_prediction_before_filtering(monkeypatch):
    from scripts.gpu import verify_allocation_model as model

    original = model.make_case

    def mixed(rng):
        owners, blocks, device = original(rng)
        blocks.update(
            shared=({"0", "1"}, 32, True),
            free_a=(set(), 1 << 33, True),
            free_b=(set(), 17, True),
        )
        return owners, blocks, device

    monkeypatch.setattr(model, "make_case", mixed)
    model.verify(31715, "closure", Counter())
    empty = model.predict_release(model.inventory({}, {}, 0), [])
    monkeypatch.setattr(model, "_idle_prediction", lambda row: empty)
    with pytest.raises(AssertionError, match="idle membership"):
        model.verify(31715, "closure", Counter())
