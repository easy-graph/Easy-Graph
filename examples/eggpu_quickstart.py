"""Plan or run two rounds of graph analysis and check each result."""

import argparse

import easygraph as eg


def example_graph():
    graph = eg.DiGraph()
    graph.add_weighted_edges_from(
        [
            ("a", "b", 2),
            ("a", "c", 8),
            ("b", "c", 1),
            ("c", "d", 4),
            ("d", "a", 1),
            ("d", "b", 2),
        ]
    )
    graph.add_node("isolated")
    return graph


def check_cycle(steps):
    ranks, components, hops, costs = (step.value for step in steps)
    assert set(ranks) == {"a", "b", "c", "d", "isolated"}
    assert abs(sum(ranks.values()) - 1) < 1e-6
    # Check the PageRank balance at each node, including the dangling isolate.
    base = (0.15 + 0.85 * ranks["isolated"]) / 5
    incoming = {
        "a": ranks["d"] / 2,
        "b": (ranks["a"] + ranks["d"]) / 2,
        "c": ranks["a"] / 2 + ranks["b"],
        "d": ranks["c"],
        "isolated": 0,
    }
    for node, share in incoming.items():
        assert abs(ranks[node] - (base + 0.85 * share)) < 1e-6
    assert len(components) == 2
    assert {"a", "b", "c", "d"} in components and {"isolated"} in components
    assert hops == {"a": 0, "b": 1, "c": 1, "d": 2}
    assert costs == {"a": {"a": 0, "b": 2, "c": 3, "d": 7}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--devices", type=int, nargs="+", metavar="ID")
    group.add_argument("--count", type=int)
    parser.add_argument(
        "--dry-run", action="store_true", help="preview without execution"
    )
    args = parser.parse_args()

    print(eg.gpu.info())
    graph = example_graph()
    if args.devices is None and not args.dry_run:
        print(eg.gpu.recommend(graph, "pagerank", count=args.count))

    result = graph.run(
        "w1",
        source="a",
        devices=args.devices,
        count=args.count,
        dry_run=args.dry_run,
    )
    if args.dry_run:
        print(result)
        for step in result.steps:
            print(step.operation, step.reason)
        return
    assert [(step.cycle, step.operation) for step in result.steps] == [
        (cycle, op) for cycle in range(2) for op in ("pr", "wcc", "bfs", "sssp")
    ]
    for step in result.steps:
        print(
            f"cycle {step.cycle + 1}  {step.operation:5}  {step.backend:11}  "
            f"GPUs {step.devices!s:8}  {step.elapsed_ms:8.3f} ms"
        )
        assert step.backend == ("cooperative" if step.devices else "default")
        if args.devices is not None and step.devices != tuple(args.devices):
            raise RuntimeError(f"{step.operation} did not use GPUs {args.devices}")
        if args.count is not None and len(step.devices) != args.count:
            raise RuntimeError(f"{step.operation} did not use {args.count} GPUs")
    check_cycle(result.steps[:4])
    check_cycle(result.steps[4:])
    print("Minimum cost from a to c =", result.last("sssp")["a"]["c"])
    print("BFS hops from a to c =", result.last("bfs")["c"])
    print("Weak components =", len(result.last("wcc")))
    print("Prepared bytes =", result.cache["prepared_bytes"])
    print("Reused bytes =", result.cache["reused_bytes"])


if __name__ == "__main__":
    main()
