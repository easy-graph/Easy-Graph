"""Exercise the native triangle planner without a CUDA build or device."""

import os
import shutil
import subprocess

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest


def test_triangle_plan_requires_reverse_edges():
    cxx = shutil.which("c++")
    if not cxx or os.name != "posix":
        pytest.skip("POSIX C++ compiler required")
    runtime = Path(__file__).resolve().parents[2] / "gpu_easygraph" / "runtime"
    source = r"""
#include "triangle_count_plan.h"
#include <stdexcept>

int main() {
    using namespace gpu_easygraph::runtime;
    const int row[] = {0, 2, 4, 6, 8};
    const int cycle[] = {1, 2, 0, 3, 0, 3, 1, 2};
    const auto plan = make_triangle_plan(row, 5, cycle, 8, 1, "edge_work");
    if (triangle_plan_cpu_count(plan, plan.owners[0]) != 0)
        throw std::runtime_error("unexpected triangle in a four-cycle");

    // Same degrees and four forward edges, but 1 -> 2 has no reverse.
    const int asymmetric[] = {1, 2, 0, 2, 0, 3, 0, 1};
    try {
        make_triangle_plan(row, 5, asymmetric, 8, 1, "edge_work");
    } catch (const std::invalid_argument&) {
        return 0;
    }
    throw std::runtime_error("accepted asymmetric CSR");
}
"""
    cmd = [cxx, "-std=c++11", "-pthread", "triangle_count_plan.cpp", "-x", "c++", "-"]
    with TemporaryDirectory() as folder:
        exe = Path(folder) / "triangle"
        subprocess.run(
            [*cmd, "-o", exe],
            cwd=runtime,
            input=source,
            text=True,
            check=True,
            timeout=120,
        )
        subprocess.run([exe], check=True, timeout=10)
