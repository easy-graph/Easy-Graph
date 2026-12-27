"""CPU fault injection for the GPU qualification receipts."""
import hashlib
import json
import os
import subprocess
import sys

from dataclasses import replace
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def test_saved_routes_require_a_complete_physical_identity(tmp_path):
    from easygraph.gpu._sssp_policy import ROUTES_SCHEMA
    from easygraph.gpu._sssp_policy import load_sssp_policy_routes
    from easygraph.gpu._sssp_policy import normalize_device_binding

    uuid = "GPU-01234567-89ab-cdef-0123-456789abcdef"
    card = dict(logical=0, physical=2, uuid=uuid.upper(), pci_bus_id="0000:81:00.0")
    assert normalize_device_binding([card])[0][:2] == (2, uuid)
    for value in ("GPU-", "GPU-fake", uuid[:-1], uuid + "0", uuid[:-1] + "z"):
        with pytest.raises(ValueError, match="Full GPU UUID"):
            normalize_device_binding([dict(card, uuid=value)])
    with pytest.raises(ValueError, match="Repeated physical"):
        normalize_device_binding([card, dict(card, logical=1, physical=1, uuid=uuid)])

    # A replacement board can occupy the same PCI slot as the qualified one.
    path = tmp_path / "routes.json"
    path.write_text(
        json.dumps(dict(schema=ROUTES_SCHEMA, frozen_before_formal=True, routes=[]))
    )
    new_card = dict(device_id=0, pci_bus_id=card["pci_bus_id"], uuid=uuid[:-1] + "0")
    with pytest.raises(ValueError, match="CUDA logical topology"):
        load_sssp_policy_routes(
            path,
            extension_path=None,
            eligible_groups=[(0,)],
            observed_device_binding=[card],
            cuda_topology={"devices": [new_card]},
        )


def test_native_bindings_follow_loaded_files(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    from qualify_capability_route import bind_native

    package = tmp_path / "easygraph"
    first = package / "gpu/_arena/lib"
    other = tmp_path / "other"
    first.mkdir(parents=True)
    other.mkdir()
    bfs, delta = "libeggpu_native_bfs.so", "libdevice_delta_ieee_v3.so"
    cpp = "cpp_easygraph" + EXTENSION_SUFFIXES[0]
    for path in (first / bfs, first / delta, other / delta, other / bfs, other / cpp):
        path.write_bytes(path.relative_to(tmp_path).as_posix().encode())
    bridge = SimpleNamespace(lib=SimpleNamespace(_name=str(first / bfs)))
    sssp = SimpleNamespace(
        lib=bridge.lib, _delta_lib=SimpleNamespace(_name=str(other / delta))
    )
    engine = SimpleNamespace(native_bfs=bridge, native_sssp=sssp)
    session = SimpleNamespace(
        _backend=SimpleNamespace(backend=SimpleNamespace(session=engine))
    )
    monkeypatch.delenv("EGGPU_QUALIFY_ARENA_LIBRARY_DIR", raising=False)
    monkeypatch.delenv("EGGPU_QUALIFY_NATIVE_DSO", raising=False)
    monkeypatch.setitem(
        sys.modules, "cpp_easygraph", SimpleNamespace(__file__=str(other / cpp))
    )
    with pytest.raises(RuntimeError, match=delta):
        bind_native(package, session, {})
    monkeypatch.setenv("EGGPU_QUALIFY_ARENA_LIBRARY_DIR", str(other))
    with pytest.raises(RuntimeError, match=bfs):
        bind_native(package, session, {})
    bridge.lib._name = str(other / bfs)
    with pytest.raises(RuntimeError, match="cpp_easygraph"):
        bind_native(package, session, {})
    monkeypatch.setenv("EGGPU_QUALIFY_NATIVE_DSO", str(other / cpp))
    bindings = {}
    bind_native(package, session, bindings)
    assert bindings == {
        "native/" + name: hashlib.sha256((other / name).read_bytes()).hexdigest()
        for name in (bfs, delta, cpp)
    }


def _inject_fault():
    from importlib import import_module

    from qualify_capability_route import references
    from test_capability_dispatch import _fake_managed

    from easygraph.gpu import Session
    from easygraph.gpu._arena_output import _certify_wcc_producer
    from easygraph.gpu._arena_output import _register_download
    from easygraph.gpu._core import CoreManagedSession

    entry = import_module(sys.argv.pop(1))
    fault = sys.argv.pop(1)

    def arena(cls, inputs, **options):
        data = inputs["g"]
        nodes, weights = data["nodes"].copy(), data["weights"].copy()
        edges = data.get("edges")
        if edges is None:
            edges = np.column_stack(
                (np.repeat(nodes, np.diff(data["offsets"])), nodes[data["indices"]])
            )
        initial = weights.copy()

        def query(graph, algorithm, parameters):
            costs = weights
            if algorithm == "weighted_pr" and fault != "copy":
                costs = initial if fault == "stale" else (weights > 0)
            values = references(nodes, edges, costs, parameters.get("source", -9))[
                algorithm
            ].copy()
            _register_download(values)
            if algorithm == "wcc":
                _certify_wcc_producer(values)
            return values

        def update(graph, batch):
            for u, v, weight in batch["set"]:
                weights[(edges[:, 0] == u) & (edges[:, 1] == v)] = weight
            backend._test_version += 1

        record = SimpleNamespace(base_edges=SimpleNamespace(_expanded_pairs=None))
        engine = SimpleNamespace(
            journal=SimpleNamespace(_records={"g": record}),
            arena=SimpleNamespace(slots={}),
        )
        adapter = SimpleNamespace(
            session=engine, query=query, last={}, close=lambda: None
        )
        backend = _fake_managed(CoreManagedSession, nodes, adapter)
        backend.producer_profiles = {
            "g": dict(
                dense_endpoint_temporary_bytes=0,
                canonical_dense_endpoint_bytes_avoided=16 * len(edges),
            )
        }
        session = cls(backend, kind="cpu-test")
        session.update = update
        return session

    Session.arena = classmethod(arena)
    if fault == "copy":
        original = Session.query

        def copied(*args):
            result = original(*args)
            if result.algorithm != "weighted_pr":
                return result
            values = result.values.copy()
            values.flags.writeable = False
            return replace(result, values=values)

        Session.query = copied
    entry.main()


@pytest.mark.parametrize(
    "entry,fault,optimize",
    [
        ("qualify_arena_output_ownership", "copy", False),
        ("qualify_arena_output_ownership", "copy", True),
        ("qualify_capability_route", "binary", False),
        ("qualify_public_csr", "binary", False),
        ("qualify_public_csr", "stale", True),
    ],
)
def test_rejects_incorrect_public_result(tmp_path, entry, fault, optimize):
    script = Path(__file__).resolve()
    output = tmp_path / "receipt.json"
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        PYTHONPATH=os.pathsep.join([str(script.parents[2]), *map(str, sys.path)]),
    )
    env.pop("PYTHONOPTIMIZE", None)
    env.pop("EGGPU_ARENA_LIBRARY_DIR", None)
    process = subprocess.run(
        [
            sys.executable,
            "-B",
            *(["-O"] if optimize else []),
            str(script),
            entry,
            fault,
            "--execute-gpu",
            "--output",
            str(output),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert process.returncode != 0 and output.is_file(), process.stdout + process.stderr
    receipt = json.loads(output.read_text())
    assert receipt["status"] == "FAILED"
    assert ("bridge array" if fault == "copy" else "weighted_pr") in receipt["error"]


if __name__ == "__main__":
    _inject_fault()
