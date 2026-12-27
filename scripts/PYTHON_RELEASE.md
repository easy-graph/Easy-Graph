# Preparing and checking an EasyGraph release

The manual wheel workflow validates packages by default. Leave
**Validate without publishing to PyPI** selected for a rehearsal.
Only the release owner should clear it on an approved `pybind11` commit.

## Default dependencies

EasyGraph installs a compatible PyTorch release automatically when its saved policy
lists an ordinary CPython wheel for the user's Python minor, OS and CPU family
on PyPI. Where no such wheel is listed, the default installation omits PyTorch.
Core graph algorithms and the C++ extension remain usable. Importing EasyGraph
without PyTorch emits one warning linking to the
[official installation page](https://pytorch.org/get-started/locally/).

The build uses the saved snapshot to generate default dependency metadata.
At runtime EasyGraph checks the current Python environment and loads PyTorch
on demand. A compatible PyTorch installation is usable even when the snapshot
omits a default dependency for that platform.

### Refresh the policy

Run the checker from the repository root.

```sh
python -m pip install packaging
python scripts/check_pytorch_support.py \
  --python-versions 3.8 3.9 3.10 3.11 3.12 3.13 3.14 3.15 \
  --write-policy
```

Append the new Python minor to this command when it is released. The checker
uses https://pypi.org/pypi/torch/json and only counts stable, non-yanked torch>=2.0
wheels matching the Python version, architecture and Requires-Python metadata.
It handles both ordinary CPython ABI tags and older macOS `cpXY-none` wheels.
Free-threaded/debug wheels do not enable ordinary CPython dependencies.

The official PyTorch index can provide additional builds. After installing
one, restart Python so EasyGraph can detect it.

The table checks platform/CPU families at the Python minor's `.0` baseline.
It does not prove support for every OS release, libc, GPU or dependent package.
Default Linux PyTorch dependencies are omitted when building on musl/Alpine because
the current PyPI PyTorch Linux wheels require glibc. Keep the same libc family
when building and installing the corresponding platform wheel.

## Update the release inputs

1. Review `easygraph/_torch_compatibility.json`. Every non-null row becomes a
   platform- and Python-specific PyTorch version interval in `setup.py`. Pip can
   choose a compatible older wheel based on OS/libc tags. The policy records
   minimum macOS versions for release review. Avoid encoding them using
   `platform_release` comparisons, because older pip versions evaluate those
   comparisons on other operating systems and reject non-version kernel names.
   If that minimum rises above EasyGraph's wheel deployment target, review the
   target and default dependency policy before publishing.
   On Linux with CPython 3.10 or newer the minimum is at least PyTorch 2.5.1
   for interoperability with NumPy 2 and CuPy 14. Intervals that include
   PyTorch before 2.3 require NumPy<2 for compatibility
   with its older binary ABI. Newer Python intervals retain NumPy 2 support.
2. Set `__version__` in `easygraph/_version.py` and `PYPI_VERSION` in
   `wheel_publish.yml` to the approved public version (`1.7.0`). Keep any
   [private Linux CUDA wheel](#private-linux-cuda-wheel) out of the PyPI artifacts.
   The default wheel builds the CPU extension and offers CuPy through the
   `cuda12` and `cuda13` extras.
3. Check `python_requires` and the Python classifiers in `setup.py`. The
   release covers standard CPython 3.8 through 3.15 (`>=3.8,<3.16`).
   Update the corresponding range in `scripts/wheel_smoke.py` when support changes.
4. Compare `[tool.cibuildwheel]` in `pyproject.toml` with **both** overrides
   in `wheel_publish.yml`. The first `CIBW_BUILD` selects `cp38-*` through
   `cp313-*` and the second selects `cp314-*` and `cp315-*`. Keep a builder
   that supports each older interpreter. Match the runner architectures and
   `skip` rules to the expected targets in `scripts/_release.py`.

## Check the archives locally

Start with a clean checkout including the pybind11 submodule and a build
environment with `build` installed. This POSIX example tests each archive in
its own environment without preinstalling torch. On Windows, use the environment's
`Scripts/python.exe`.

```sh
set -e
checkout="$PWD"
work=$(mktemp -d)
export EASYGRAPH_ENABLE_GPU=OFF CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg
python -m build --sdist --wheel --outdir "$work"
cd "$work"
for archive in *.whl *.tar.gz; do
    python -m venv "$archive.env"
    py="$archive.env/bin/python"
    "$py" -m pip install --no-cache-dir packaging "./$archive"
    "$py" -m pip check
    "$py" -I "$checkout/scripts/wheel_smoke.py"
    "$py" -m pip uninstall -y Python-EasyGraph
    "$py" -I -c 'from importlib.util import find_spec; assert not find_spec("easygraph") and not find_spec("cpp_easygraph")'
done
cd "$checkout"
```

The smoke check verifies the installed package and extension paths, version,
Requires-Python, nonempty kernel files and absence of standalone commands.
It checks both CUDA extras against their CuPy requirements and Python version
markers without installing CuPy.
It compares the applicable PyTorch interval and NumPy guard with the saved
policy and the actual installation. It resolves `eg.gpu.Session.native` without
starting CUDA and checks `eg.gpu.info()` with devices hidden. It also tests
Graph/DiGraph conversion, degree centrality, Python and C++ PageRank,
SciPy conversion and hypergraph message passing. Without PyTorch it requires
one import warning and a clear dependency error with the installation URL.

## Private Linux CUDA wheel

Build the separate `Session.native` and Arena wheel offline from the approved
1.7.0 sdist. Keep it outside `dist/`, the 34 CPU wheels and PyPI. Copy
`scripts/build_cuda_wheel.py` to a work directory on glibc Linux. Use standard
CPython 3.10–3.15 with pip, setuptools >=70.1, packaging >=20.9 and wheel >=0.42
already available in that interpreter. Put CUDA 12 or 13 with nvcc, cuobjdump
and cuSPARSE on PATH alongside CMake >=3.27, Make or Ninja and a compatible
C++17 compiler. Use a fresh output directory per ABI and architecture list.
Read the digest from the trusted release manifest.

```sh
set -eu
src=dist/python_easygraph-1.7.0.tar.gz
read -r sha filename < dist/sdist.sha256
python3.12 -IB build_cuda_wheel.py build "$src" native --sha256 "$sha" --archs 89
```

For CC 8.0 and 8.9 together use `--archs '80;89'`. The builder hides GPUs,
uses the active build tools and applies the build tag once (`1cu128sm89` for
CUDA 12.8 and CC 8.9). It checks RECORD, the package contents and every
CUDA container in the extension, both Arena libraries and the frontier
fatbin, then cross-checks the image counts with cuobjdump. Keep `build.json`
beside the wheel. Save the printed `build.json SHA-256` in the trusted build
log for this ABI and architecture list. The receiver needs that digest
independently of the transferred directory.

Run the upgrade check separately with the same Python ABI and compatible
glibc, driver and CUDA runtime. Use the CPU builder's trusted
`reports/out.sha256` for that ABI. Supply local dependency wheels including
packaging, the matching CuPy extra, monitoring and all transitive dependencies.
Repeat `--wheelhouse` for additional directories or set local `PIP_FIND_LINKS`.
Set `BUILD_SHA256` from the trusted build log. Computing it from the received
`build.json` would allow a replacement wheel and receipt to pass together.

```sh
read -r cpu_sha cpu < reports/out.sha256
python3.12 -IB build_cuda_wheel.py verify-upgrade "$src" native --sha256 "$sha" \
  --build-sha256 "$BUILD_SHA256" \
  --from-wheel "$cpu" --from-sha256 "$cpu_sha" --wheelhouse /path/to/wheels \
  --device 0 --report upgrade-0.json
```

For 1.7.0 the verifier matches both wheels to the sdist before installing
anything. It tests the CPU wheel with the selected extra in a temporary
venv, then uses `--force-reinstall --no-deps` to replace it at the same
version. A pinned 1.6.3 or 1.6.3+eggpu.36 CPU wheel exercises a version
upgrade. For v56 it checks that `_eggpu_console.py`, `EGGPU` and `mygpu`
are present before the upgrade and gone afterwards. It checks installed
files, imports, dependencies, smoke tests and removal. Omit `--device` for
installation checks alone.

For each target GPU keep the job's device visibility and pass its visible
ordinal. The bundled path check requires all 15 precompiled kernels to load
and 90 numerical checks to pass across the bundled and source implementations.
Use a fresh report path to retain the digests, device, `bundled_paths` counts
and Arena receipt.

## Validate and publish a specific commit

1. PRs into `pybind11` and `test/release-1.7` exercise the wheel matrix and
   CPU tests. The release workflow invokes `test.yaml` on its own commit for
   both new and reused builds. Linux 3.12 installs the selected sdist outside
   the checkout. The pytest process checks the installed Python and native
   module paths and runs all four `pytest.ini` groups with `-m "not gpu"`
   from a temporary directory. The native community tests, release checks,
   `test_csr_archive.py`, `test_query_labels.py` and `test_capability_dispatch.py`
   must each record passing tests.
   `python -I scripts/gpu/verify_operators.py --counts 0` compares CPU results
   with independent references.
2. For hardware qualification, the GPU owner should use the corresponding
   CUDA build on allocated hardware with the devices visible. Use
   [verify-upgrade with --device](#private-linux-cuda-wheel) for the
   bundled path, native snapshot and Arena checks. It passes the installed package
   location to `qualify_capability_route.py`. Separately, on two allocated GPUs,
   `python -I scripts/gpu/verify_operators.py --counts 1 2` checks the
   cooperative CuPy backend across edits.
3. Select the approved `pybind11` commit for the manual rehearsal. Confirm
   the run SHA and the validated list of 34 wheels and one sdist. Each
   interpreter needs a manylinux x86-64, Windows AMD64, macOS Intel and
   macOS arm64 wheel. CPython 3.14 and 3.15 also need musllinux x86-64.
4. To publish the checked files, the release owner dispatches on `pybind11`
   at **the same SHA**, with `build_only` off and the successful build's
   numeric `artifact_run_id`. The run must belong to this repository and
   workflow. If the branch moved or any artifact expired, rebuild at the
   approved commit. An empty ID builds fresh files. Only the bundle created
   by the current validation job goes to the `pypi` environment.
5. For a partial upload, reuse the original build. Before staging files, the
   workflow compares every existing filename and SHA-256 digest on PyPI with
   the verified set. A mismatch stops publication. Only missing files are
   uploaded. If all files already match, the upload job is skipped.

The `[torch]` extra remains an explicit request for PyTorch and graph-learning
dependencies. Installing that extra on a platform with no PyPI PyTorch wheel
can fail during dependency resolution. Use the official installer first where
necessary. Optional `torch_geometric`, `torch_scatter` and scikit-learn features
need their own dependencies and separate tests.
