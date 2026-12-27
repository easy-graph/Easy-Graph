"""Check a default installation in a clean environment outside the checkout."""

import json
import math
import os
import platform
import runpy
import warnings

from importlib.machinery import ExtensionFileLoader
from importlib.metadata import PackageNotFoundError
from importlib.metadata import distribution
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path

from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.specifiers import Specifier
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import Version


ROOT = Path(__file__).resolve().parents[1]
POLICY = "easygraph/_torch_compatibility.json"
RESOURCES = {
    POLICY,
    "easygraph/datasets/samples/blogcatalog.mat",
    "easygraph/gpu/session.py",
    "easygraph/gpu/_csr_archive.py",
    "easygraph/gpu/_sssp_policy.py",
    "easygraph/gpu/_bit_closeness.cuh",
    "easygraph/gpu/_bounded_paths.cuh",
    "easygraph/gpu/_brandes.cuh",
    "easygraph/gpu/_buckets.cuh",
    "easygraph/gpu/_buckets_pack.cuh",
    "easygraph/gpu/_centrality.cuh",
    "easygraph/gpu/_centrality_frontier.cuh",
    "easygraph/gpu/_components.cuh",
    "easygraph/gpu/_components_small.cuh",
    "easygraph/gpu/_ego.cuh",
    "easygraph/gpu/_forest.cuh",
    "easygraph/gpu/_frontier.cuh",
    "easygraph/gpu/_path_merge.cuh",
    "easygraph/gpu/_peeling.cuh",
    "easygraph/gpu/_rank_delta.cuh",
    "easygraph/gpu/_rank_exchange.cuh",
    "easygraph/gpu/_rank_prepare.cuh",
    "easygraph/gpu/_rank_projection.cuh",
    "easygraph/gpu/_rank_rows.cuh",
    "easygraph/gpu/_resident_rank.cuh",
    "easygraph/gpu/_reverse_pairs.cuh",
    "easygraph/gpu/_row_pieces.cuh",
    "easygraph/gpu/_strong.cuh",
    "easygraph/gpu/_transpose.cuh",
    "easygraph/gpu/_triangles.cuh",
    "easygraph/gpu/_union.cuh",
    "easygraph/gpu/_arena/native/native_bridge.cu",
    "easygraph/gpu/_arena/native/device_delta_ieee_v3.cu",
    "easygraph/gpu/_arena/native/device_delta_shared.cuh",
}
RETIRED = {
    "_eggpu_console.py",
    "easygraph/tests/test_releaseci.py",
    "easygraph/gpu/__main__.py",
    "easygraph/gpu/_admission.py",
    "easygraph/gpu/_analysis_inputs.py",
    "easygraph/gpu/_analyze.py",
    "easygraph/gpu/_graph_prompt.py",
    "easygraph/gpu/_live.py",
    "easygraph/gpu/_monitor.py",
    "easygraph/gpu/_placement_report.py",
    "easygraph/gpu/_profile_cli.py",
    "easygraph/gpu/_queue_cost.py",
    "easygraph/gpu/_queue_preview.py",
    "easygraph/gpu/_record_script.py",
    "easygraph/gpu/_replay.py",
    "easygraph/gpu/_reservations.py",
    "easygraph/gpu/_scheduler.py",
    "easygraph/gpu/_terminal.py",
    "easygraph/gpu/_timeline.py",
    "easygraph/gpu/_trace.py",
    "easygraph/gpu/_workflow_report.py",
    "easygraph/gpu/_workflow_tuning.py",
}


def check_files(files, size, required=RESOURCES):
    missing = [name for name in required if name not in files or not size(name)]
    if missing:
        raise ValueError(f"Missing or empty package resources: {sorted(missing)}")
    for name in files:
        if (
            name in RETIRED
            or name.startswith("easygraph/egmgpu/")
            or ".data/scripts/" in name
        ):
            raise ValueError(f"Unexpected package file: {name}")


def check_metadata(metadata, expected_version):
    if canonicalize_name(metadata["Name"]) != "python-easygraph":
        raise ValueError(f"Unexpected distribution: {metadata['Name']}")
    if metadata["Version"] != expected_version:
        raise ValueError(f"Expected {expected_version}, found {metadata['Version']}")
    if SpecifierSet(metadata["Requires-Python"]) != SpecifierSet(">=3.8,<3.16"):
        raise ValueError(f"Unexpected Requires-Python: {metadata['Requires-Python']}")
    extras = set(metadata.get_all("Provides-Extra", []))
    if "monitor" in extras or not {"cuda12", "cuda13", "torch"} <= extras:
        raise ValueError(f"Unexpected extras: {extras}")

    # Wheels and the sdist carry the same Python markers. Check both sides
    # of the CuPy cutoff even when the release validator runs on Python 3.12.
    gpu = []
    for req in map(Requirement, metadata.get_all("Requires-Dist", [])):
        name = canonicalize_name(req.name)
        if name.startswith("cupy") or name == "nvidia-ml-py":
            gpu.append((name, req))
    for minor in range(8, 16):
        env = {"python_version": f"3.{minor}", "python_full_version": f"3.{minor}.0"}
        for extra, minimum in (("", None), ("cuda12", "13"), ("cuda13", "13.6")):
            expected = set()
            if extra:
                expected.add(("nvidia-ml-py", SpecifierSet(">=12.535.77")))
                if minor >= 10:
                    expected.add((f"cupy-{extra}x", SpecifierSet(f">={minimum}")))
            selected = {
                (name, req.specifier)
                for name, req in gpu
                if req.marker is None or req.marker.evaluate(dict(env, extra=extra))
            }
            if selected != expected:
                raise ValueError(
                    f"Unexpected GPU dependencies for {extra or 'default'} "
                    f"on Python 3.{minor}: {selected}"
                )


def check_dependencies(policy, requires, env, libc, installed_torch):
    """Compare the default marker selection and installation with the saved row."""
    if policy["schema_version"] != 1:
        raise ValueError("Unknown PyTorch policy")
    (target,) = (
        item["id"]
        for item in policy["targets"]
        if item["sys_platform"] == env["sys_platform"]
        and item["platform_system"] == env["platform_system"]
        and env["platform_machine"] in item["platform_machines"]
    )
    (row,) = (
        item
        for item in policy["support"]
        if item["target_id"] == target
        and item["python_version"] == env["python_version"]
    )
    expected = row["torch_version"] is not None and (
        env["sys_platform"] != "linux" or libc == "glibc"
    )
    active = [
        req
        for req in map(Requirement, requires)
        if req.marker is None or req.marker.evaluate(dict(env, extra=""))
    ]
    torch = [req for req in active if req.name.lower() == "torch"]
    numpy = [req for req in active if req.name.lower() == "numpy"]
    if not numpy or not any(req.name.lower() == "scipy" for req in active):
        raise ValueError("Missing default NumPy or SciPy dependency")
    if any(req.name.lower().startswith("cupy") for req in active):
        raise ValueError("CuPy must be optional")
    if not expected:
        if torch or installed_torch is not None:
            raise ValueError(f"Unexpected default PyTorch for {target}: {torch}")
        return

    minimum = Version(row["minimum_torch_version"])
    if env["sys_platform"] == "linux" and Version(env["python_version"]) >= Version(
        "3.10"
    ):
        minimum = max(minimum, Version("2.5.1"))
    interval = SpecifierSet(f">={minimum},<={row['torch_version']}")
    if len(torch) != 1 or torch[0].specifier != interval:
        raise ValueError(f"Expected Requires-Dist torch{interval}, found {torch}")
    if installed_torch is None or installed_torch not in interval:
        raise ValueError(f"Expected torch{interval}, installed {installed_torch}")
    if minimum < Version("2.3") and not any(
        spec == Specifier("<2") for req in numpy for spec in req.specifier
    ):
        raise ValueError("Missing NumPy<2 guard for older PyTorch wheels")


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    dist = distribution("Python-EasyGraph")
    expected = runpy.run_path(str(ROOT / "easygraph/_version.py"))["__version__"]
    check_metadata(dist.metadata, expected)
    files = {path.as_posix() for path in dist.files}

    def installed_size(name):
        path = dist.locate_file(name)
        return path.stat().st_size if path.is_file() else 0

    check_files(files, installed_size)
    assert not any(
        item.group in {"console_scripts", "gui_scripts"} for item in dist.entry_points
    )
    policy = json.loads(dist.locate_file(POLICY).read_text(encoding="utf-8"))
    assert policy == json.loads((ROOT / POLICY).read_text(encoding="utf-8"))
    try:
        installed_torch = version("torch")
    except PackageNotFoundError:
        installed_torch = None
    check_dependencies(
        policy,
        dist.requires,
        default_environment(),
        platform.libc_ver()[0],
        installed_torch,
    )
    has_torch = installed_torch is not None
    assert (find_spec("torch") is not None) == has_torch

    import cpp_easygraph

    assert isinstance(cpp_easygraph.__spec__.loader, ExtensionFileLoader)
    binary = Path(cpp_easygraph.__file__).resolve()
    assert binary.name in files and binary == dist.locate_file(binary.name).resolve()
    cuda = hasattr(cpp_easygraph, "cpp_gpu_device_csr_cache_stats")
    if os.environ.get("EASYGRAPH_ENABLE_GPU") == "OFF":
        assert not cuda
    if not cuda:
        assert "easygraph/gpu/_frontiers.fatbin" not in files
    for name in ("libeggpu_native_bfs.so", "libdevice_delta_ieee_v3.so"):
        assert name not in files
        relative = f"easygraph/gpu/_arena/lib/{name}"
        if cuda and platform.system() == "Linux":
            import ctypes

            assert relative in files and installed_size(relative)
            ctypes.CDLL(str(dist.locate_file(relative)))
        else:
            assert relative not in files

    with warnings.catch_warnings(record=True) as import_warnings:
        warnings.simplefilter("always")
        import easygraph as eg

    torch_warnings = [
        item
        for item in import_warnings
        if "EasyGraph: PyTorch is not installed" in str(item.message)
    ]
    assert len(torch_warnings) == (0 if has_torch else 1)
    if torch_warnings:
        print(str(torch_warnings[0].message))

    for module in (eg, eg.gpu):
        path = module.__name__.replace(".", "/") + "/__init__.py"
        assert path in files
        assert Path(module.__file__).resolve() == dist.locate_file(path).resolve()
    assert eg.__version__ == dist.version
    assert not eg.gpu.info().devices
    assert callable(eg.gpu.Session.native)

    # Exercise the compiled result projection in each installed CPython ABI.
    import numpy as np

    from easygraph.gpu._prepared_graph import PreparedGraph
    from easygraph.utils.gpu_eggpu_backend import _ordered_path_mapping

    graph = eg.DiGraph()
    graph.add_nodes_from(range(3))
    graph.add_edge(0, 2, cost=1)
    graph.add_edge(0, 1, cost=1)
    prepared = PreparedGraph(graph, None)
    offsets, targets = cpp_easygraph._graph_topology_csr(
        graph.adj, prepared.index, True
    )
    assert offsets.tolist() == [0, 2, 2, 2] and targets.tolist() == [1, 2]
    prepared.csr("cost")
    costs = np.array([0, 1, 1], dtype=np.float32)
    first = _ordered_path_mapping(prepared, 0, costs, "cost")
    assert list(first.items()) == [(0, 0.0), (2, 1.0), (1, 1.0)]
    (order,) = prepared._path_orders.values()
    first.clear()
    assert list(_ordered_path_mapping(prepared, 0, costs, "cost")) == [0, 2, 1]
    assert next(iter(prepared._path_orders.values())) is order
    graph[0][2]["cost"] = 3
    prepared.refresh()
    assert not prepared._path_orders
    prepared.csr("cost")
    costs[2] = 3
    assert list(_ordered_path_mapping(prepared, 0, costs, "cost")) == [0, 1, 2]

    from scipy.sparse import csr_matrix

    for graph_type in (eg.Graph, eg.DiGraph):
        graph = graph_type()
        graph.add_edges_from([(0, 1), (1, 2), (2, 0)])
        native = graph.cpp()
        assert isinstance(native, (cpp_easygraph.Graph, cpp_easygraph.DiGraph))
        assert native.number_of_nodes() == 3
        assert native.number_of_edges() == 3
        native.add_edge(2, 3, weight=2.0)
        assert native.number_of_nodes() == 4
        assert native.number_of_edges() == 4
        restored = native.py()
        assert restored.is_directed() == graph.is_directed()
        assert restored[2][3]["weight"] == 2.0
        native.remove_node(3)
        assert native.number_of_nodes() == 3
        assert native.number_of_edges() == 3

    graph = eg.Graph()
    graph.add_edges_from([(0, 1), (1, 2), (2, 0)])
    native = graph.cpp()
    python_pagerank = eg.pagerank(graph)
    assert set(python_pagerank) == {0, 1, 2}
    assert all(math.isclose(value, 1.0 / 3.0) for value in python_pagerank.values())
    centrality = cpp_easygraph.cpp_degree_centrality(native)
    assert set(centrality) == {0, 1, 2}
    assert all(math.isclose(value, 1.0) for value in centrality.values())
    pagerank = cpp_easygraph.cpp_pagerank(native)
    assert len(pagerank) == 3
    assert all(math.isclose(value, 1.0 / 3.0) for value in pagerank)

    matrix = csr_matrix([[0.0, 2.0], [2.0, 0.0]])
    converted = eg.from_scipy_sparse_matrix(matrix)
    assert converted.number_of_nodes() == 2
    assert converted.number_of_edges() == 1
    assert converted[0][1]["weight"] == 2.0

    if has_torch:
        import torch

        array = np.array([1.0, 2.0], dtype=np.float32)
        assert np.array_equal(torch.from_numpy(array).numpy(), array)
        hypergraph = eg.Hypergraph(num_v=3, e_list=[[0, 1], [1, 2]])
        features = torch.tensor([[1.0], [2.0], [3.0]])
        assert torch.allclose(hypergraph.v2e(features), torch.tensor([[1.5], [2.5]]))
        assert torch.allclose(
            hypergraph.v2v(features), torch.tensor([[1.5], [2.0], [2.5]])
        )
        print("PyTorch {}: hypergraph message passing passed".format(torch.__version__))
    else:
        for operation in (lambda: eg.Hypergraph(num_v=3), lambda: graph.A):
            try:
                operation()
            except ImportError as error:
                assert "https://pytorch.org/get-started/locally/" in str(error)
            else:
                raise AssertionError(
                    "A PyTorch-dependent feature did not report its missing dependency"
                )

    print(f"EasyGraph {dist.version}: Python, C++ and SciPy smoke checks passed")


if __name__ == "__main__":
    main()
