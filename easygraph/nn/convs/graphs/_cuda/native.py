"""Lazy native builds keyed by source contents, architecture and PyTorch ABI."""

import ctypes as C
import functools
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).parent / "native"


def folder(arch):
    key = hashlib.sha256(
        str(
            (
                arch,
                torch.__version__,
                torch.version.cuda,
                torch.__file__,
                torch._C._GLIBCXX_USE_CXX11_ABI,
                sys.prefix,
            )
        ).encode()
    )
    for p in [Path(__file__), *sorted(ROOT.glob("*.*"))]:
        key.update(p.read_bytes())
    return (
        Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache"))
        / "easygraph"
        / "gcn"
        / key.hexdigest()[:24]
    )


def arch():
    major, minor = torch.cuda.get_device_capability()
    return str(major) + str(minor)


@functools.lru_cache(None)
def _build(name, cap, fused=False):
    import fcntl

    cache = folder(cap)
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    target = cache / (name + ("_fused" if fused else "") + ".so")
    with (cache / "compile.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.is_file():
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                out = Path(tmp) / target.name
                if name == "host":
                    cmd = [
                        os.environ.get("CXX", "g++"),
                        "-O3",
                        "-std=c++17",
                        "-fPIC",
                        "-shared",
                        "-fopenmp",
                        "-fno-strict-aliasing",
                        "-Wl,-z,defs",
                        *sorted(ROOT.glob("*.cc")),
                    ]
                else:
                    nvcc = Path(sys.prefix) / "bin" / "nvcc"
                    if not nvcc.is_file():
                        nvcc = Path(shutil.which("nvcc") or "nvcc")
                    cuda = nvcc.resolve().parent.parent
                    cmd = [
                        nvcc,
                        "-O3",
                        "--std=c++17",
                        "--shared",
                        "-Xcompiler=-fPIC",
                        "--cudart=shared",
                        "-arch=sm_" + cap,
                        ROOT / (name + ".cu"),
                    ]
                    for foldername in ("lib", "lib64"):
                        cmd += [
                            "-L" + str(cuda / foldername),
                            "-Xlinker",
                            "-rpath=" + str(cuda / foldername),
                        ]
                    if fused:
                        t = Path(torch.__file__).resolve().parent
                        cmd += [
                            "--expt-relaxed-constexpr",
                            "-DEASYGRAPH_FUSED",
                            "-D_GLIBCXX_USE_CXX11_ABI="
                            + str(int(torch._C._GLIBCXX_USE_CXX11_ABI)),
                            "-I" + str(t / "include"),
                            "-I" + str(t / "include/torch/csrc/api/include"),
                            "-L" + str(t / "lib"),
                            "-lc10",
                            "-lc10_cuda",
                            "-ltorch_cpu",
                            "-ltorch_cuda",
                            "-Xlinker",
                            "-rpath=" + str(t / "lib"),
                        ]
                p = subprocess.run([*cmd, "-o", out], capture_output=True, text=True)
                if p.returncode:
                    raise RuntimeError(
                        name + " compilation failed: " + p.stderr[-1200:]
                    )
                os.replace(out, target)
    lib = C.CDLL(str(target))
    if name == "host":
        for op in ("logical", "permute", "model", "scan", "pack16", "counts", "repack"):
            getattr(lib, op).restype = None
    if name == "aggregate":
        lib.aggregate.argtypes = [C.c_void_p] * 6 + [
            C.c_int,
            C.c_void_p,
            C.c_int,
            C.c_int,
            C.c_void_p,
        ]
        lib.fused = fused
        if fused:
            lib.epilogue_forward.argtypes = [C.c_void_p] * 5 + [
                C.c_int64,
                C.c_int,
                C.c_double,
                C.c_void_p,
            ]
            lib.epilogue_backward.argtypes = [C.c_void_p] * 4 + [
                C.c_int64,
                C.c_double,
                C.c_void_p,
            ]
            lib.epilogue_error.argtypes = [C.c_int]
            lib.epilogue_error.restype = C.c_char_p
        else:
            lib.epilogue_error = lambda rc: ("CUDA error %s" % rc).encode()
    return lib


@functools.lru_cache(None)
def gpu_kernels(device):
    cap = arch()
    if torch.__version__.startswith("2.6."):
        try:
            return _build("aggregate", cap, True)
        except (OSError, RuntimeError):
            # Keep scheduled CSR usable on toolchains without the activation ABI.
            pass
    return _build("aggregate", cap)


def native():
    cap = arch()
    return _build("host", cap), _build("hybrid", cap)
