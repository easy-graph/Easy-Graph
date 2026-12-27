"""Explicit GPU qualification; importing this file never starts CUDA.

Run only through the experiment owner's resource-controlled job launcher:
  PYTHONPATH=. python tests/gpu/qualify_capability_route.py --execute-gpu --output receipt.json
For an installed build, point --expected-package at its easygraph directory.
This tiny semantic check is not a performance measurement or a paper result.
"""
import argparse
import hashlib
import heapq
import json
import os
import sys

from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from time import perf_counter


def _arena_directory(package):
    external = os.environ.get("EGGPU_QUALIFY_ARENA_LIBRARY_DIR")
    return Path(external).resolve() if external else package / "gpu/_arena/lib"


def checked_package(expected_package, *scripts):
    """Validate the actual imports without changing the caller's import order."""
    import easygraph

    directory = Path(__file__).resolve().parent
    if any(Path(script).resolve().parent != directory for script in scripts):
        raise RuntimeError("Qualification scripts come from different directories")
    expected = (
        directory.parents[1] / "easygraph"
        if expected_package is None
        else Path(expected_package)
    )
    expected = expected.resolve()
    package = Path(easygraph.__file__).resolve().parent
    if package != expected:
        raise RuntimeError(f"Loaded easygraph from {package}, expected {expected}")
    configured = os.environ.get("EGGPU_ARENA_LIBRARY_DIR")
    if configured is not None and Path(configured).resolve() != _arena_directory(
        package
    ):
        raise RuntimeError(f"Unexpected EGGPU_ARENA_LIBRARY_DIR: {configured}")
    from easygraph.gpu import Session

    if (
        Path(sys.modules[Session.__module__].__file__).resolve()
        != package / "gpu/session.py"
    ):
        raise RuntimeError("Session is not from the expected easygraph package")
    for name, module in tuple(sys.modules.items()):
        if module is not None and name.startswith("easygraph."):
            path = getattr(module, "__file__", None)
            if not path or package not in Path(path).resolve().parents:
                raise RuntimeError(f"Unexpected import location for {name}: {path}")
    return package


def bind_native(package, session, bindings):
    # The loaders capture defaults at import. Check the live handles before close.
    engine = session._backend.backend.session
    directory = _arena_directory(package)
    bridge = directory / "libeggpu_native_bfs.so"
    delta = directory / "libdevice_delta_ieee_v3.so"
    for library, expected in (
        (engine.native_bfs.lib, bridge),
        (engine.native_sssp.lib, bridge),
        (engine.native_sssp._delta_lib, delta),
    ):
        actual = Path(library._name).resolve()
        if actual != expected:
            raise RuntimeError(
                f"Loaded arena library from {actual}, expected {expected}"
            )
    libraries = [bridge, delta]
    # A source checkout without the optional extension can expose a namespace package.
    cpp = sys.modules.get("cpp_easygraph")
    origin = getattr(cpp, "__file__", None)
    if origin:
        path = Path(origin).resolve()
        external = os.environ.get("EGGPU_QUALIFY_NATIVE_DSO")
        expected = Path(external).resolve() if external else package.parent / path.name
        if path != expected or path.name not in {
            "cpp_easygraph" + s for s in EXTENSION_SUFFIXES
        }:
            raise RuntimeError(
                f"Unexpected cpp_easygraph extension: {path}, expected {expected}"
            )
        libraries.append(path)
    elif hasattr(cpp, "_graph_ordered_rows"):
        raise RuntimeError("Missing cpp_easygraph extension origin")
    for path in libraries:
        name = "native/" + path.name
        if name in bindings:
            continue
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
        bindings[name] = digest.hexdigest()


def source_bindings(package, *scripts):
    # Check lazy imports too, including the actual bridge and download producer.
    checked_package(package, *scripts)
    bindings = {}
    for path in sorted(package.rglob("*.py")):
        name = "easygraph/" + path.relative_to(package).as_posix()
        bindings[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    for script in (__file__, *scripts):
        path = Path(script).resolve()
        bindings["tests/gpu/" + path.name] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    return bindings


def references(nodes, edges, weights, source):
    import numpy as np

    n = len(nodes)
    labels = {int(node): i for i, node in enumerate(nodes)}
    if source not in labels:
        raise ValueError("Source absent from the reference graph")
    start = labels[source]
    adjacency = [[] for _ in nodes]
    matrix = np.zeros((n, n), dtype=np.float64)
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for (u, v), weight in zip(edges, weights):
        a, b = labels[int(u)], labels[int(v)]
        adjacency[a].append((b, float(weight)))
        matrix[a, b] = float(weight)
        x, y = root(a), root(b)
        parent[max(x, y)] = min(x, y)

    def distance(weighted):
        d = np.full(n, np.inf)
        d[start] = 0
        queue = [(0.0, start)]
        while queue:
            value, u = heapq.heappop(queue)
            if value != d[u]:
                continue
            for v, w in adjacency[u]:
                candidate = value + (w if weighted else 1.0)
                if candidate < d[v]:
                    d[v] = candidate
                    heapq.heappush(queue, (candidate, v))
        return d

    ranks = {}
    for name, graph in [
        ("pr", (matrix != 0).astype(float)),
        ("weighted_pr", matrix.copy()),
    ]:
        # Zero-weight edges remain topology edges for the unweighted projection.
        if name == "pr":
            graph.fill(0.0)
            for u, v in edges:
                graph[labels[int(u)], labels[int(v)]] = 1.0
        sums = graph.sum(axis=1)
        transition = np.divide(
            graph, sums[:, None], out=np.zeros_like(graph), where=sums[:, None] != 0
        )
        transition[sums == 0] = 1.0 / n
        ranks[name] = np.linalg.solve(
            np.eye(n) - 0.85 * transition.T, np.full(n, 0.15 / n)
        )
    return dict(
        bfs=distance(False),
        sssp=distance(True),
        wcc=np.array([root(i) for i in range(n)], dtype=float),
        **ranks,
    )


def check_query(
    session, nodes, source, algorithm, expected, outputs, bridge_outputs=None
):
    import numpy as np

    parameters = {"source": source} if algorithm in ("bfs", "sssp") else {}
    result = session.query("g", algorithm, parameters)
    values = result.values
    if bridge_outputs is not None and (
        len(bridge_outputs) != len(outputs) + 1 or values is not bridge_outputs[-1][0]
    ):
        raise AssertionError(
            f"{algorithm} public query did not return the bridge array"
        )
    if values.shape != nodes.shape or values.dtype != np.float64:
        raise AssertionError(f"{algorithm} did not return one float64 per node")
    np.testing.assert_array_equal(result.node_ids, nodes)
    if parameters and result.contract.source_label != source:
        raise AssertionError(f"{algorithm} lost the original source label")
    if algorithm in ("pr", "weighted_pr"):
        np.testing.assert_allclose(
            values, expected, atol=1e-9, rtol=1e-9, err_msg=algorithm
        )
    else:
        np.testing.assert_array_equal(values, expected)
    if not values.flags.owndata or values.flags.writeable:
        raise AssertionError(f"{algorithm} must return an immutable owning array")
    if any(np.shares_memory(values, old.values) for old, _ in outputs):
        raise AssertionError(f"{algorithm} reused a previous output")
    outputs.append((result, values.copy()))
    return dict(
        algorithm=algorithm,
        complete=True,
        immutable=True,
        independent=True,
        **parameters,
    )


def run(device, *, expected_package=None):
    import numpy as np

    package = checked_package(expected_package)
    from easygraph.gpu import Session
    from easygraph.gpu import StaleRequestError

    nodes = np.array([-9, 4, 10, 11, 13, 99], dtype=np.int64)
    edges = np.array(
        [[-9, 4], [-9, 10], [4, 10], [10, -9], [10, 11], [13, 99]], dtype=np.int64
    )
    weights = np.array([1.25, 3.0, 2.5, 4.75, 0.0, 3.125], dtype=np.float64)
    payload = dict(nodes=nodes.copy(), edges=edges.copy(), weights=weights.copy())
    algorithms = ("bfs", "sssp", "wcc", "pr", "weighted_pr")
    outputs, checks, bindings = [], [], {}
    started = perf_counter()
    with Session.create(
        {"g": payload},
        devices=(device,),
        state_model="journal",
        algorithms=algorithms,
        budget_bytes=256 << 20,
        pr_tolerance_l1=1e-11,
        pr_max_iter=2000,
    ) as session:
        plan = session.dispatch_plan.to_dict()
        if plan["backend"] != "arena" or plan["input_kind"] != "owned_coo":
            raise AssertionError("Expected the owned COO arena route")
        if set(session.capabilities().algorithms) != set(algorithms):
            raise AssertionError("Unexpected arena capabilities")
        for repetition, source in enumerate((-9, 10)):
            expected = references(nodes, edges, weights, source)
            for algorithm in algorithms:
                check = check_query(
                    session, nodes, source, algorithm, expected[algorithm], outputs
                )
                checks.append(dict(check, repetition=repetition))
        stale = session.request("g", "sssp", {"source": 10})
        session.update("g", {"set": np.array([[-9.0, 4.0, 5.5]])})
        try:
            session.execute(stale)
        except StaleRequestError:
            pass
        else:
            raise AssertionError(
                "Pre-update request executed against a different version"
            )
        changed = weights.copy()
        changed[0] = 5.5
        check_query(
            session,
            nodes,
            10,
            "sssp",
            references(nodes, edges, changed, 10)["sssp"],
            outputs,
        )
        bind_native(package, session, bindings)
    for result, original in outputs:
        np.testing.assert_array_equal(result.values, original)
        if result.values.flags.writeable:
            raise AssertionError("COO output became writable after close")
    return dict(
        status="PASS_GPU_SEMANTICS",
        performance_eligible=False,
        plan=plan,
        checks=checks,
        update_and_stale_request=True,
        all_outputs_survive_close=True,
        full_outputs=len(outputs),
        qualification_seconds=perf_counter() - started,
        source_bindings={**source_bindings(package), **bindings},
    )


def qualify(run, description):
    parser = argparse.ArgumentParser(
        description=description,
        epilog=(
            "For separate builds, pin the expected arena library directory with "
            "EGGPU_QUALIFY_ARENA_LIBRARY_DIR and the expected cpp_easygraph file with "
            "EGGPU_QUALIFY_NATIVE_DSO. These checks do not change loader paths."
        ),
    )
    parser.add_argument("--execute-gpu", action="store_true", required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--expected-package",
        type=Path,
        help="Expected easygraph package directory (default: this checkout)",
    )
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        stream = args.output.open("x", encoding="utf8")
    except FileExistsError:
        parser.error("A fresh qualification output is required")
    with stream:
        try:
            receipt = run(args.device, expected_package=args.expected_package)
            document = json.dumps(receipt, indent=2, allow_nan=False)
        except BaseException as error:
            failed = dict(
                status="FAILED",
                performance_eligible=False,
                error=f"{type(error).__name__}: {error}",
            )
            stream.write(json.dumps(failed, indent=2) + "\n")
            raise
        stream.write(document + "\n")
    return receipt


def main():
    receipt = qualify(run, __doc__)
    print(json.dumps({k: v for k, v in receipt.items() if k != "source_bindings"}))


if __name__ == "__main__":
    main()
