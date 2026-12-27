# Build and verify an EasyGraph wheel

## Local build

Start from a clean checkout including its pinned
`cpp_easygraph/pybind11` submodule. Select a standard 64-bit CPython 3.8–3.15
environment with a C++ compiler, `build` and the `[build-system].requires`
packages from [pyproject.toml](../pyproject.toml).

Each script creates a fresh `build/` in its own checkout, then runs
`python -m build --wheel --no-isolation` to write one wheel to `dist/`.
If `build/` already exists, the script stops and leaves it untouched.
Move it outside the checkout before retrying, even after a failed build.
Reusing it can put modules removed from the source tree into the new wheel.

| Platform | Command from the repository root |
| --- | --- |
| Linux | `bash scripts/build_easygraph_linux.sh` or `bash scripts/build_packages_linux.sh` |
| macOS | `bash scripts/build_easygraph_macos.sh` |
| Windows (PowerShell) | `.\scripts\build_easygraph_windows.bat` |

The default wheel includes the CPU extension. The `cuda12` and `cuda13` extras
request CuPy only on Python 3.10 or newer, as specified in [setup.py](../setup.py).
On Python 3.8 and 3.9, installing either extra can succeed without installing
CuPy. Native CUDA sessions require a separate Linux build with the CUDA
toolkit and `EASYGRAPH_ENABLE_GPU=ON`.

## Verify one wheel

After rebuilding with the same interpreter, check the new wheel's file list
from the checkout root. Use the exact filename printed by the successful
build and confirm that any modules removed since the first build are absent.

```sh
python -m zipfile -l "dist/exact-wheel-filename.whl"
```

For each check, create and activate a fresh virtual environment outside the
checkout. The examples assume the checkout is at `../Easy-Graph`. Replace
`1.7.0` with the exact expected distribution version throughout.

For a local build, install the single wheel printed by the build command.

```sh
python -m pip install packaging "../Easy-Graph/dist/exact-wheel-filename.whl"
```

To check an already published version from the configured index, use a fresh
environment and require a wheel for EasyGraph.

```sh
python -m pip install --no-cache-dir --only-binary=Python-EasyGraph packaging "Python-EasyGraph==1.7.0"
```

After a successful install, run these checks in Bash or PowerShell 7+.
In older PowerShell versions, run each line without `&&` and stop on failure.

```sh
python -I -c "from importlib.metadata import version; v = version('Python-EasyGraph'); assert v == '1.7.0', v" &&
python -m pip check &&
python -I "../Easy-Graph/scripts/wheel_smoke.py"
```

## Release references

[wheel_publish.yml](../.github/workflows/wheel_publish.yml) defines the release
builders for Linux, Windows and both Mac architectures. It uses the
`cibuildwheel` settings in [pyproject.toml](../pyproject.toml). Keep the
platform tags produced by the build and repair tools. Local scripts never
publish packages. The retired `upload_easygraph.sh` exits with an error.

For an offline PyTorch probe, run the checker from the repository root with a
saved PyPI response. Keep partial reports separate from the packaged policy.

```sh
python scripts/check_pytorch_support.py --pypi-json torch.json --python-versions 3.15 --output report.json
```

Only a full check can refresh the packaged policy. See the
[Python release checklist](PYTHON_RELEASE.md) and [troubleshooting](Solution.md).
