# Wheel troubleshooting

Follow the [local build and verification steps](README.md) for the checkout
and Python environment you want to test.

## The build cannot find pybind11 or a build tool

Check that `cpp_easygraph/pybind11/CMakeLists.txt` exists in the checkout.
The CMake build uses the pinned submodule. The local scripts use the active
Python environment, so check its build requirements against
[pyproject.toml](../pyproject.toml).

## Pip cannot find a compatible wheel

Run `python -m pip debug --verbose` in the fresh test environment. Compare
its supported tags with the wheel's Python, ABI and platform tags. Check the
distribution version in [`_version.py`](../easygraph/_version.py) and the
Python range in [setup.py](../setup.py).

On Linux, use `auditwheel show <wheel>` to inspect the native dependencies
and compatible platform tags. Renaming a wheel cannot change its ABI.
On macOS, check `python -c "import platform; print(platform.machine())"`
to confirm the selected interpreter's architecture.

## Windows reports a locked Conda archive

If Conda reports `Could not remove or rename`, close programs using the
environment and see the [Conda file lock discussion](https://stackoverflow.com/questions/62215850/warning-conda-gateways-diskunlink-or-rename-to-trash140).
