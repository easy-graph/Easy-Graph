import json
import os
import platform
import re
import runpy
import shlex
import subprocess
import sys

from pathlib import Path

import setuptools

from packaging.version import Version
from setuptools.command.build_ext import build_ext


# Adapted from https://github.com/pybind/cmake_example
PLAT_TO_CMAKE = {
    "win32": "Win32",
    "win-amd64": "x64",
    "win-arm32": "ARM",
    "win-arm64": "ARM64",
}

ROOT = Path(__file__).resolve().parent
VERSION = runpy.run_path(str(ROOT / "easygraph" / "_version.py"))["__version__"]


class CMakeBuild(build_ext):
    def build_extension(self, ext):
        gpu = os.environ.get("EASYGRAPH_ENABLE_GPU", "").strip().upper()
        enabled = gpu in {"1", "TRUE", "ON", "YES"}
        output = (Path.cwd() / self.get_ext_fullpath(ext.name)).resolve()
        extdir = output.parent
        # setuptools reuses build/lib.* across CUDA and CPU builds. Only
        # invalidate generated files inside its own unsymlinked staging tree.
        if (
            sys.platform.startswith("linux")
            and extdir.parent == ROOT / "build"
            and extdir.name.startswith("lib.")
        ):
            gpu_dir = extdir / "easygraph" / "gpu"
            outputs = [gpu_dir / "_frontiers.fatbin"]
            for name in ("libeggpu_native_bfs.so", "libdevice_delta_ieee_v3.so"):
                outputs.extend((extdir / name, gpu_dir / "_arena" / "lib" / name))
            for path in outputs:
                if path.parent.resolve() == path.parent:
                    path.unlink(missing_ok=True)
        # Set feature defaults on every build, even if CMake reuses a cache.
        cmake_args = [
            f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={extdir}",
            f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY_RELEASE={extdir}",
            f"-DPython_EXECUTABLE={sys.executable}",
            "-DPYBIND11_FINDPYTHON=ON",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DEASYGRAPH_ENABLE_OPENMP=ON",
            "-DEGMGPU_ENABLE_NCCL=OFF",
            f"-DEASYGRAPH_ENABLE_GPU={'ON' if enabled else 'OFF'}",
        ]
        generator = os.environ.get("CMAKE_GENERATOR", "")
        if self.compiler.compiler_type == "msvc":
            # Ninja/NMake and legacy generators with an arch reject -A.
            if not any(x in generator for x in ("NMake", "Ninja", "ARM", "Win64")):
                cmake_args += ["-A", PLAT_TO_CMAKE[self.plat_name]]

        if sys.platform.startswith("darwin"):
            import sysconfig

            # Match the interpreter's minimum OS on newer build machines.
            target = os.environ.get(
                "MACOSX_DEPLOYMENT_TARGET"
            ) or sysconfig.get_config_var("MACOSX_DEPLOYMENT_TARGET")
            if target:
                cmake_args += [f"-DCMAKE_OSX_DEPLOYMENT_TARGET={target}"]
            archs = re.findall(r"-arch (\S+)", os.environ.get("ARCHFLAGS", ""))
            if archs:
                cmake_args += ["-DCMAKE_OSX_ARCHITECTURES={}".format(";".join(archs))]

        cmake_args += shlex.split(
            os.environ.get("CMAKE_ARGS", ""), posix=os.name != "nt"
        )
        build_args = ["--config", "Release"]
        if "CMAKE_BUILD_PARALLEL_LEVEL" not in os.environ and self.parallel:
            build_args += [f"-j{self.parallel}"]
        build_temp = Path(self.build_temp) / ext.name
        build_temp.mkdir(parents=True, exist_ok=True)
        subprocess.run(["cmake", str(ROOT), *cmake_args], cwd=build_temp, check=True)
        subprocess.run(
            ["cmake", "--build", ".", *build_args], cwd=build_temp, check=True
        )
        if not output.is_file():
            raise RuntimeError(f"CMake did not produce {output.name}")


def default_torch_requirements():
    # Refresh explicitly with scripts/check_pytorch_support.py before releases.
    # Never query the network while building package metadata.
    policy_path = ROOT / "easygraph" / "_torch_compatibility.json"
    with policy_path.open(encoding="utf-8") as stream:
        policy = json.load(stream)
    if policy["schema_version"] != 1:
        raise ValueError("Unsupported PyTorch compatibility policy schema")
    targets = {target["id"]: target for target in policy["targets"]}
    requirements = []
    for row in policy["support"]:
        if row["torch_version"] is None:
            continue
        target = targets[row["target_id"]]
        # PyPI's Linux torch wheels target glibc, not musl/Alpine.
        if (
            target["sys_platform"] == "linux"
            and sys.platform == "linux"
            and platform.libc_ver()[0] != "glibc"
        ):
            continue
        machines = " or ".join(
            "platform_machine == '{}'".format(machine)
            for machine in target["platform_machines"]
        )
        marker = (
            "python_version == '{}' and sys_platform == '{}' and "
            "platform_system == '{}' and platform_python_implementation == 'CPython' "
            "and ({})"
        ).format(
            row["python_version"],
            target["sys_platform"],
            target["platform_system"],
            machines,
        )
        # Pip selects compatible OS versions from wheel platform tags. Do not
        # compare platform_release: older marker parsers evaluate every branch
        # and reject Linux kernel strings such as "6.8.0-1064-azure" as versions.
        minimum = Version(row["minimum_torch_version"])
        # On Linux, CuPy 14 requires NumPy 2 and a compatible Torch ABI.
        if target["sys_platform"] == "linux" and Version(
            row["python_version"]
        ) >= Version("3.10"):
            minimum = max(minimum, Version("2.5.1"))
        requirements.append(
            "torch>={},<={}; {}".format(minimum, row["torch_version"], marker)
        )
        # Older macOS torch binaries use NumPy 1's C ABI.
        if minimum < Version("2.3"):
            requirements.append("numpy<2; {}".format(marker))
    return requirements


setuptools.setup(
    name="Python-EasyGraph",
    version=VERSION,
    author="Fudan DataNET Group",
    author_email="mgao21@m.fudan.edu.cn",
    description="Graph and hypergraph analysis with Python, C++ and GPU acceleration",
    long_description=(ROOT / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    url="https://github.com/easy-graph/Easy-Graph",
    packages=setuptools.find_packages(include=["easygraph", "easygraph.*"]),
    license="BSD-3-Clause",
    license_files=["LICENSE", "NOTICE"],
    package_data={
        "easygraph": ["_torch_compatibility.json"],
        "easygraph.datasets": ["samples/blogcatalog.mat"],
        "easygraph.gpu": ["*.cuh"],
        "easygraph.gpu._arena": ["native/*.cu", "native/*.cuh"],
    },
    classifiers=[
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "Programming Language :: Python :: 3.14",
        "Programming Language :: Python :: 3.15",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.8, <3.16",
    install_requires=[
        "numpy>=1.23; python_version < '3.14'",
        "numpy>=2.0; python_version >= '3.14'",
        "tqdm>=4.49.0",
        "joblib>=1.2.0",
        "six>=1.16.0",
        "gensim>=4.3.3; python_version < '3.14'",
        "scikit-learn>=0.24.0; python_version<'3.14'",
        "scipy>=1.8.0; python_version<'3.14'",
        "scipy>=1.18.1; python_version>='3.14'",
        "pandas>=1.1.0; python_version<'3.14'",
        "matplotlib",
        "requests",
        "optuna",
        "fastjsonschema",
    ]
    + default_torch_requirements(),
    extras_require={
        "test": [
            "pytest>=7",
            "networkx>=2.8",
            "packaging",
            "pyyaml",
            "lxml<6; python_version < '3.9'",
            "lxml; python_version >= '3.9'",
            "scikit-learn>=0.24; python_version >= '3.14'",
        ],
        "cuda12": [
            "cupy-cuda12x>=13; python_version >= '3.10'",
            "nvidia-ml-py>=12.535.77",
        ],
        "cuda13": [
            "cupy-cuda13x>=13.6; python_version >= '3.10'",
            "nvidia-ml-py>=12.535.77",
        ],
        "torch": [
            # PyG 2.8.1 imports torch.jit.script, which is absent in torch 2.16.
            "torch>=2.0,<2.16",
            "torch_geometric>=2.3",
        ],
    },
    cmdclass={"build_ext": CMakeBuild},
    ext_modules=[setuptools.Extension("cpp_easygraph", sources=[])],
)
