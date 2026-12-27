"""Exercise the host centrality traversal without a CUDA or extension build."""

import os
import shutil
import subprocess
import tempfile

from pathlib import Path

import pytest


def test_large_path_costs():
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    root = Path(__file__).resolve().parents[2]
    header = root / "gpu_easygraph/functions/centrality/host_paths.h"
    if not compiler or not header.is_file():
        pytest.skip("requires a source checkout and a C++ compiler")
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "centrality"
        flags = ["-std=c++11", "-O2", "-I", str(root)]
        subprocess.run(
            [compiler, *flags, "-x", "c++", "-", "-o", str(binary)],
            input=_PROGRAM,
            text=True,
            check=True,
        )
        lines = subprocess.check_output([str(binary)], text=True).splitlines()

    # Compare closeness in edge units so a rounded-to-zero result cannot pass.
    walk, cutoff, separate, paired, finite, mixed = [
        list(map(float, line.split())) for line in lines
    ]
    for result in (walk, separate):
        assert result == pytest.approx([2 / 3, 0, 1, 0], rel=5e-15, abs=0)
    assert cutoff == pytest.approx([1 / 2, 1, 1, 0], rel=5e-15, abs=0)
    # Distances in units of 2**1021 are 3, 4, 5, 9, 6. Two paths tie at 9.
    assert paired == pytest.approx([5 / 27, 0, 0, 1.5, 0.5, 0, 0], rel=5e-15, abs=0)
    assert finite == pytest.approx([8 / 45, 0, 0, 1, 0, 0, 0], rel=5e-15, abs=0)
    assert mixed == pytest.approx([1, 1, 1, 1], rel=5e-15, abs=0)


_PROGRAM = r"""
#include "gpu_easygraph/functions/centrality/host_paths.h"
#include <iomanip>
#include <iostream>

using eg_centrality::Worker;
struct Graph { std::vector<int> V, E; };

void show(double closeness, const Worker& worker) {
    std::cout << closeness;
    for (double score : worker.scores) std::cout << ' ' << score;
    std::cout << '\n';
}

int main() {
    std::cout << std::setprecision(17);
    const double inf = std::numeric_limits<double>::infinity();
    const Graph chain{{0, 1, 2, 2}, {1, 2}};
    const double costs[] = {1e308, 1e308};
    Worker path(3, true, true, 0, true), capped(3, true, true, 0, true);
    show(path.walk(chain, costs, 0, false, inf) * 1e308, path);
    show(capped.walk(chain, costs, 0, true, 1e308) * 1e308, capped);
    Worker bc(3, true, true), cc(3, false, true);
    bc.run<true, true>(chain, costs, 0, false, inf);
    show(cc.run<true, false>(chain, costs, 0, false, inf) * 1e308, bc);

    // The first candidates for both 4 and 5 overflow. Only 5 has a finite shortcut.
    const Graph fork{{0, 3, 5, 7, 8, 8, 8}, {1, 2, 3, 4, 5, 4, 5, 4}};
    const double u = std::ldexp(1., 1021);
    const double weights[] = {3*u, 4*u, 5*u, 7*u, 6*u, 5*u, 2*u, 4*u};
    for (double limit : {inf, 6*u}) {
        Worker pair(6, true, true);
        show(pair.run<true, true, true>(fork, weights, 0, false, limit) * u, pair);
    }

    // A large reverse edge must not shrink the short path for the next source.
    const Graph cycle{{0, 1, 2}, {1, 0}};
    const double both[] = {std::numeric_limits<double>::max(), 1e-307};
    Worker reuse(2, false, true), single(2, false, true, 0, true);
    for (int i : {0, 1}) {
        std::cout << reuse.run<true, false>(cycle, both, i, false, inf) * both[i] << ' ';
        std::cout << single.walk(cycle, both, i, false, inf) * both[i] << ' ';
    }
    std::cout << '\n';
}
"""
