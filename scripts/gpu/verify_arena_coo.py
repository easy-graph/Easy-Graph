"""Check direct COO preparation against the full NumPy builder, without CUDA.

Report host conversion time only. Import, data generation, and the subsequent
validation of both outputs are excluded. No previous JIT is required.
"""

import argparse
import json

from statistics import median
from time import perf_counter_ns

import numpy as np

from easygraph.gpu._arena.canonical_csr_v4 import prepare
from easygraph.gpu._prepared_graph import _native


def measure(size, gap, repeats):
    native = getattr(_native(), "_graph_ordered_rows", None)
    if native is None:
        raise RuntimeError("A current cpp_easygraph CPU or GPU build is required")
    labels = gap * np.arange(size, dtype=np.int64) - size
    # Four valid targets per source, including a self loop for some rows.
    source = np.arange(size, dtype=np.int64)
    first = (7 * source) % (size - 3)
    targets = first[:, None] + np.arange(4)
    pairs = np.column_stack((labels.repeat(4), labels[targets.ravel()]))
    costs = (np.arange(len(pairs)) % 65).astype(np.float64) / 8

    def numpy_builder():
        r, _, _ = prepare(labels.copy(), pairs, costs.copy(), "eggpu")
        return r["offsets"], r["indices"], r["weights"]

    def native_builder():
        answer = native(labels.copy(), pairs, costs)
        if answer is None or len(answer) < 3:
            raise RuntimeError("Native conversion did not return all three CSR arrays")
        return answer[:3]

    timings = {"numpy": [], "native": []}
    methods = [("numpy", numpy_builder), ("native", native_builder)]
    for rep in range(repeats + 1):
        output = {}
        for name, fn in methods[:: 1 if rep % 2 == 0 else -1]:
            start = perf_counter_ns()
            output[name] = fn()
            duration = (perf_counter_ns() - start) / 1e6
            if rep:
                timings[name].append(duration)
        for expected, actual in zip(output["numpy"], output["native"]):
            np.testing.assert_array_equal(actual, expected)
            if any(np.shares_memory(actual, a) for a in (labels, pairs, costs)):
                raise RuntimeError("The producer retained a caller buffer")
        del expected, actual, output
    return dict(
        nodes=size,
        edges=len(pairs),
        label_stride=gap,
        samples_ms=timings,
        median_ms={k: median(v) for k, v in timings.items()},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, default=250000)
    parser.add_argument("--repeats", type=int, default=6)
    args = parser.parse_args()
    if not 4 <= args.nodes <= 4000000 or args.repeats < 1:
        parser.error("Expected 4 to 4000000 nodes and at least one timed repeat")
    for gap in (1, 3):
        print(json.dumps(measure(args.nodes, gap, args.repeats)), flush=True)


if __name__ == "__main__":
    main()
