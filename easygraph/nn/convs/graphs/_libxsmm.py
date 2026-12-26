"""Optional Linux CPU operator.

Install once with python -m easygraph.nn.convs.graphs._libxsmm ARCHIVE.
Pass --download instead to explicitly fetch the pinned LIBXSMM source archive.
No package installation, network or compilation happens on import.
"""

import ctypes
import functools
import hashlib
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

_REVISION = "80090603e43f6ddc870cc42e1403dd0af07744cc"
_DIGEST = "5ee733ccbfe8b79f61e4ea87e5defbbaf51f80a851eb3cf00a0946e4d230d999"
_SOURCE = Path(__file__).with_name("weighted.cpp")


def _target():
    key = hashlib.sha256(_SOURCE.read_bytes())
    key.update(
        str((_REVISION, torch.__version__, torch.__file__, platform.machine())).encode()
    )
    root = Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache"))
    return root / "easygraph" / "gcn" / key.hexdigest()[:24] / "weighted.so"


def build(archive):
    """Build in a private cache directory on the user's current CPU."""
    import tarfile
    from urllib.request import urlopen

    if sys.platform != "linux" or platform.machine() not in ("x86_64", "AMD64"):
        raise RuntimeError("This indexed reduction backend requires x86-64 Linux.")
    target = _target()
    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        work = Path(tmp)
        if archive is None:
            archive = work / "source.tar.gz"
            with urlopen(
                "https://codeload.github.com/libxsmm/libxsmm/tar.gz/" + _REVISION,
                timeout=90,
            ) as response:
                archive.write_bytes(response.read())
        if hashlib.sha256(archive.read_bytes()).hexdigest() != _DIGEST:
            raise ValueError(
                "Unexpected LIBXSMM archive. Expected revision " + _REVISION
            )
        with tarfile.open(archive) as package:
            package.extractall(
                work, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {})
            )
        lib = work / ("libxsmm-" + _REVISION)
        subprocess.run(
            [
                "make",
                "-j" + str(min(4, os.cpu_count() or 1)),
                "STATIC=1",
                "BLAS=0",
                "FORTRAN=0",
                "PIC=PIC",
                "WERROR=0",
                "lib/libxsmm.a",
            ],
            cwd=lib,
            check=True,
        )
        torchlib = Path(torch.__file__).resolve().parent / "lib"
        omp = next(torchlib.glob("libgomp*.so*"), None)
        cc = os.environ.get("CXX", "g++")
        subprocess.run(
            [
                cc,
                "-std=c++17",
                "-fPIC",
                "-O3",
                "-ffp-contract=off",
                "-fno-fast-math",
                "-fopenmp",
                "-I" + str(lib / "include"),
                "-c",
                str(_SOURCE),
                "-o",
                "weighted.o",
            ],
            cwd=work,
            check=True,
        )
        subprocess.run(
            [
                cc,
                "-shared",
                "-Wl,-z,defs",
                "-Wl,--wrap=getenv",
                "-Wl,--exclude-libs,ALL",
                "-Wl,-rpath," + str(torchlib),
                "-o",
                "weighted.so",
                "weighted.o",
                str(lib / "lib/libxsmm.a"),
                str(omp) if omp else "-lgomp",
                "-lm",
                "-ldl",
                "-lpthread",
                "-lrt",
            ],
            cwd=work,
            check=True,
        )
        os.replace(work / "weighted.so", target)
    library.cache_clear()
    return target


@functools.lru_cache(None)
def library():
    path = _target()
    if not path.exists():
        raise FileNotFoundError(
            "LIBXSMM backend not installed. Run python -m easygraph.nn.convs.graphs._libxsmm --download to enable it."
        )
    lib = ctypes.CDLL(str(path))
    lib.xs_size.argtypes = [ctypes.c_int64]
    lib.xs_arch.restype = ctypes.c_char_p
    lib.eg_csr_ranges.argtypes = [ctypes.c_void_p] * 6 + [
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_int64,
    ]
    return lib


class WeightedCSR:
    """Partition cumulative edge counts at whole-row boundaries once per matrix."""

    def __init__(self, adj, threads):
        self.arrays = tuple(t.contiguous() for t in adj.csr())
        row, col, weight = self.arrays
        self.n = len(row) - 1
        if (
            any(t.device.type != "cpu" or t.ndim != 1 for t in self.arrays)
            or row.dtype != torch.long
            or col.dtype != torch.long
            or weight.dtype != torch.float32
            or adj.sparse_sizes() != (self.n, self.n)
        ):
            raise ValueError("Expected square int64 CPU CSR with FP32 coefficients")
        self.threads = min(self.n, threads)
        goals = torch.arange(self.threads + 1) * col.numel() // self.threads
        self.cuts = torch.searchsorted(row, goals)
        self.cuts[-1] = self.n
        self.args = tuple(t.data_ptr() for t in self.arrays)
        self.kernel = library().eg_csr_ranges

    def matmul(self, x):
        if (
            x.ndim != 2
            or x.shape[0] != self.n
            or x.device.type != "cpu"
            or x.dtype != torch.float32
        ):
            raise ValueError("Expected FP32 CPU features in graph order")
        x = x.contiguous()
        y = torch.empty_like(x)
        actual = self.kernel(
            *self.args,
            x.data_ptr(),
            y.data_ptr(),
            self.cuts.data_ptr(),
            self.threads,
            self.n,
            x.shape[1],
        )
        if actual < 1:
            raise RuntimeError("LIBXSMM CSR reduction failed (code %d)" % actual)
        return y


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("archive", nargs="?", type=Path)
    source.add_argument("--download", action="store_true")
    print(build(parser.parse_args().archive))
