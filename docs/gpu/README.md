# EGGPU in EasyGraph

This branch adds EGGPU to the full EasyGraph package. Graph algorithms use the existing `easygraph` interface. Use `easygraph.gpu.Session` for queries and updates on a partitioned graph.

## Build

Use Python 3.10 or newer for EGGPU. A Linux GPU build also requires CMake 3.23 or newer, an NVIDIA driver, and a CUDA Toolkit with cuBLAS and cuSPARSE. Run from the repository root. Use CUDA architecture 80 for an A100 or 89 for an RTX 4090 D.

```bash
git submodule update --init cpp_easygraph/pybind11
CMAKE_BUILD_PARALLEL_LEVEL=2 EASYGRAPH_ENABLE_GPU=TRUE \
  CMAKE_ARGS="-DCMAKE_CUDA_ARCHITECTURES=80" python -m pip install .
```

## Run

```bash
CUDA_VISIBLE_DEVICES=0 EASYGRAPH_ENABLE_GPU=TRUE python examples/eggpu_functions.py
CUDA_VISIBLE_DEVICES=0,1 EGGPU_COMM_BACKEND=host_staging \
  python examples/eggpu_continuous.py --devices 0,1 --directory "$(mktemp -d)"
```

[The single-GPU example](../../examples/eggpu_functions.py) calls all 16 graph functions. [The two-GPU example](../../examples/eggpu_continuous.py) prepares the input, runs queries, and updates edge weights across graph versions.

## Source

The integration starts from EasyGraph's `pybind11` branch at `b104bff`. It combines the full EasyGraph source from EGGPU commit `3848276` with the graph-processing code published at `9702a8c`. The `main` branch in this checkout contains the standalone EGGPU release. The native extension uses the upstream pybind11 submodule at `f5fbe86`.

Two changes were recovered or checked during migration. Multigraphs preserve custom edge attribute mappings when updating parallel edges or copying a graph. The C++ build includes Linux-specific worker affinity code only when building the GPU path in the WCC module.
