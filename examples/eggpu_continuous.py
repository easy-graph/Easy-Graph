"""Change one edge weight and revisit the original graph on the same GPUs."""

import argparse

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from easygraph.gpu import Session
from easygraph.gpu.io import write_partitioned_graph


def run_example(directory, devices, budgets):
    # Check all destinations before writing even the first partition.
    versions = directory / "versions"
    if versions.is_symlink() or (versions.exists() and not versions.is_dir()):
        raise FileExistsError(f"Expected a directory at {versions}.")
    for path in (directory / "G0", directory / "topology", versions / "G1"):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Choose a fresh directory. {path} already exists.")

    n = max(16, len(devices) * 2)
    edges = np.column_stack((np.arange(n - 1), np.arange(1, n)))
    manifest = write_partitioned_graph(
        n, edges, directory / "G0", weights=np.ones(n - 1), devices=devices
    )
    topology = write_partitioned_graph(
        n, edges, directory / "topology", devices=devices
    )
    with Session.native(
        {"G0": manifest, "topology": topology},
        devices=devices,
        route="lease_sparse",
        budgets=budgets,
        policy="closure",
    ) as session:

        def query(graph, algorithm, expected):
            result = session.query(graph, algorithm, {"source": 0})
            used = result.backend_metrics["devices_used"]
            assert result.graph.backend == "native"
            assert sorted(used) == sorted(devices)
            np.testing.assert_array_equal(result.values, expected)
            print(graph, algorithm, "GPUs", used, result.values)
            return result

        original = query("G0", "sssp", np.arange(n))
        if budgets is None:
            session.retain_snapshot("G0")
        # Partition 0, its first stored edge: replace weight 1 with weight 3.
        session.commit_weights("G0", "G1", [(0, 0, 3.0)], versions)
        query("G1", "sssp", np.r_[0, np.arange(1, n) + 2])
        query("topology", "bfs", np.arange(n))
        query("G0", "sssp", np.arange(n))
        np.testing.assert_array_equal(original.values, np.arange(n))
        if budgets is None:
            session.release_snapshot("G0")
    print("Version update and revisit checks passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--devices", default="0", help="comma-separated CUDA device IDs"
    )
    parser.add_argument("--directory", type=Path, help="keep data in a fresh directory")
    parser.add_argument("--budget-mib", type=int, help="retained-state budget per GPU")
    args = parser.parse_args()
    devices = tuple(map(int, args.devices.split(",")))
    budgets = None
    if args.budget_mib is not None:
        budgets = {d: args.budget_mib * (1 << 20) for d in devices}
    if args.directory is None:
        with TemporaryDirectory() as directory:
            run_example(Path(directory), devices, budgets)
    else:
        run_example(args.directory, devices, budgets)


if __name__ == "__main__":
    main()
