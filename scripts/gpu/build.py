#!/usr/bin/env python3
"""Build optional native GPU support and arena libraries, without running CUDA.

Build outputs must be outside the source checkout. A receipt and logs are saved
beside the build. Invoke with the Python interpreter of the target environment.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time

from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

# Import the exact extension in a fresh process. CPU builds also export
# several GPU-named functions, but only CUDA builds bind the runtime.
LOAD_ONLY = """
import ctypes, importlib.util, os, sys
spec = importlib.util.spec_from_file_location('cpp_easygraph', sys.argv[1])
cpp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cpp)
if not hasattr(cpp, 'Graph') or hasattr(cpp, 'cpp_egmgpu_probe_topology') != (sys.argv[2] == 'cuda'):
    raise RuntimeError('cpp_easygraph does not match the configured build')
for path in sys.argv[3:]:
    ctypes.CDLL(path, mode=getattr(os, 'RTLD_NOW', ctypes.DEFAULT_MODE))
"""


def native_outputs(build):
    """Use the CMake file API to exclude stale libraries and other configurations."""
    reply = build / ".cmake/api/v1/reply"
    index = max(reply.glob("index-*.json"), default=None)
    if index is None:
        raise RuntimeError("Missing CMake target information for cpp_easygraph")
    model = json.loads(index.read_text())["reply"]["codemodel-v2"]["jsonFile"]
    configs = json.loads((reply / model).read_text())["configurations"]
    config = (
        configs[0]
        if len(configs) == 1
        else next((c for c in configs if c["name"] == "Release"), None)
    )
    if config is None:
        raise RuntimeError("Missing CMake Release configuration")
    targets = {t["name"]: t["jsonFile"] for t in config["targets"]}
    outputs = []
    for name in ("cpp_easygraph", "eggpu_native_bfs", "device_delta_ieee_v3"):
        if name not in targets:
            if name == "cpp_easygraph":
                raise RuntimeError("Missing cpp_easygraph target")
            continue
        target = json.loads((reply / targets[name]).read_text())
        files = [
            build / a["path"]
            for a in target.get("artifacts", ())
            if Path(a["path"]).name == target.get("nameOnDisk")
        ]
        if len(files) != 1:
            raise RuntimeError(f"Expected one library for {name}, got {files}")
        path = files[0]
        if name == "cpp_easygraph" and path.name not in {
            "cpp_easygraph" + suffix for suffix in EXTENSION_SUFFIXES
        }:
            raise RuntimeError(
                f"Expected a cpp_easygraph .so or .pyd for this Python, got {path}"
            )
        if not path.is_file():
            raise RuntimeError(f"Missing {name} output: {path}")
        outputs.append(path)
    return outputs, "gpu_easygraph" in targets


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build-dir", type=Path, required=True)
    p.add_argument("--cuda", action="store_true")
    p.add_argument("--arena", action="store_true")
    p.add_argument("--cuda-root", type=Path)
    p.add_argument("--architecture", default="80")
    p.add_argument("--nccl-include", type=Path)
    p.add_argument("--nccl-library", type=Path)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--cmake", default="cmake")
    p.add_argument("--cmake-arg", action="append", default=[])
    a = p.parse_args()
    if a.jobs < 1 or a.jobs > 2:
        p.error(
            "--jobs must be 1 or 2; raise the limit explicitly for a dedicated build"
            " host"
        )
    if a.arena and not a.cuda:
        p.error("--arena requires --cuda")
    if bool(a.nccl_include) != bool(a.nccl_library):
        p.error("provide both NCCL include and library paths")
    dest = a.build_dir.resolve()
    if dest == ROOT or ROOT in dest.parents:
        p.error("--build-dir must be outside the source checkout")
    dest.mkdir(parents=True, exist_ok=True)
    logdir = dest / ("logs-" + str(time.time_ns()))
    logdir.mkdir()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    rows = []

    def run(argv, name):
        start = time.perf_counter()
        with (logdir / name).open("w") as stream:
            proc = subprocess.run(
                argv, env=env, stdout=stream, stderr=subprocess.STDOUT
            )
        rows.append(
            dict(
                argv=argv,
                returncode=proc.returncode,
                seconds=time.perf_counter() - start,
                log=str(logdir / name),
            )
        )
        if proc.returncode:
            raise RuntimeError("Build failed; see " + str(logdir / name))

    receipt = dict(gpu_executed=False, source=str(ROOT), steps=rows, status="RUNNING")
    try:
        query = dest / "native/.cmake/api/v1/query"
        query.mkdir(parents=True, exist_ok=True)
        (query / "codemodel-v2").touch()
        cmake = [
            a.cmake,
            "-S",
            str(ROOT),
            "-B",
            str(dest / "native"),
            "-DEASYGRAPH_ENABLE_GPU=" + ("ON" if a.cuda else "OFF"),
            "-DEGMGPU_ENABLE_NCCL=" + ("ON" if a.nccl_library else "OFF"),
            "-DPYBIND11_FINDPYTHON=ON",
            "-DPython_EXECUTABLE=" + sys.executable,
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF",
        ]
        if a.cuda:
            cmake += ["-DCMAKE_CUDA_ARCHITECTURES=" + a.architecture]
            if a.cuda_root:
                cmake += [
                    "-DCUDAToolkit_ROOT=" + str(a.cuda_root.resolve()),
                    "-DCMAKE_CUDA_COMPILER=" + str(a.cuda_root.resolve() / "bin/nvcc"),
                ]
        if a.nccl_library:
            cmake += [
                "-DEGMGPU_NCCL_INCLUDE_DIR=" + str(a.nccl_include.resolve()),
                "-DEGMGPU_NCCL_LIBRARY=" + str(a.nccl_library.resolve()),
            ]
        cmake += a.cmake_arg
        run(cmake, "configure.log")
        run(
            [
                a.cmake,
                "--build",
                str(dest / "native"),
                "--config",
                "Release",
                "--target",
                "cpp_easygraph",
                "--parallel",
                str(a.jobs),
            ],
            "build.log",
        )
        outputs, cuda = native_outputs(dest / "native")
        receipt["cuda_enabled"] = cuda
        if a.cuda and not cuda:
            raise RuntimeError("CUDA build is missing the gpu_easygraph target")
        if a.arena:
            nvcc = (
                str(a.cuda_root.resolve() / "bin/nvcc")
                if a.cuda_root
                else shutil.which("nvcc")
            )
            if not nvcc:
                raise RuntimeError("nvcc not found")
            arena = ROOT / "easygraph/gpu/_arena"
            spec = importlib.util.spec_from_file_location(
                "arena_native_build", arena / "native_bridge.py"
            )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            previous = os.environ.get("EGGPU_CUDA_ARCH")
            try:
                os.environ["EGGPU_CUDA_ARCH"] = a.architecture
                receipt["arena_bridge"] = module.build(dest / "arena", nvcc)
            finally:
                if previous is None:
                    os.environ.pop("EGGPU_CUDA_ARCH", None)
                else:
                    os.environ["EGGPU_CUDA_ARCH"] = previous
            run(
                [
                    nvcc,
                    "-O3",
                    "--shared",
                    "-std=c++17",
                    "-arch=sm_" + a.architecture,
                    "-Xcompiler=-fPIC",
                    str(arena / "native/device_delta_ieee_v3.cu"),
                    "-o",
                    str(dest / "arena/libdevice_delta_ieee_v3.so"),
                ],
                "arena_delta.log",
            )
            outputs.extend(
                [
                    dest / "arena/libeggpu_native_bfs.so",
                    dest / "arena/libdevice_delta_ieee_v3.so",
                ]
            )
        # RTLD_NOW catches unresolved project symbols without launching kernels.
        run(
            [
                sys.executable,
                "-I",
                "-B",
                "-c",
                LOAD_ONLY,
                str(outputs[0]),
                "cuda" if cuda else "cpu",
                *map(str, outputs[1:]),
            ],
            "load_only.log",
        )
        source_paths = []
        for folder in ("cpp_easygraph", "gpu_easygraph", "easygraph/gpu/_arena/native"):
            source_paths.extend(
                p
                for p in (ROOT / folder).rglob("*")
                if p.is_file() and p.suffix in (".cu", ".cuh", ".h", ".cpp")
            )
        output_hashes = {}
        for path in outputs:
            try:
                key = os.path.relpath(path, dest)
            except ValueError:  # Different drives on Windows.
                key = str(path)
            output_hashes[key] = digest(path)
        receipt.update(
            status="PASS",
            dynamic_load_only="PASS; extension import; CUDA_VISIBLE_DEVICES empty",
            source_sha256={
                str(p.relative_to(ROOT)): digest(p) for p in sorted(source_paths)
            },
            outputs=output_hashes,
        )
    except Exception as exc:
        receipt.update(status="FAILED", error=str(exc))
        raise
    finally:
        (logdir / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print("Build receipt:", logdir / "receipt.json")
    print("Native module directory:", outputs[0].parent)
    if a.arena:
        print("EGGPU_ARENA_LIBRARY_DIR:", dest / "arena")


if __name__ == "__main__":
    main()
