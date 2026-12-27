"""Check native CSR fingerprints on SHA-extension and scalar builds."""

import hashlib
import os
import random
import shutil
import subprocess
import sys

from pathlib import Path

import pytest


@pytest.mark.parametrize("portable", [False, True])
def test_unaligned_incremental_sha256(tmp_path, portable):
    source = next(
        (
            p / "cpp_easygraph" / "runtime"
            for p in Path(__file__).parents
            if (p / "cpp_easygraph" / "runtime" / "egmgpu_sha256.cpp").is_file()
        ),
        None,
    )
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if source is None or compiler is None or sys.platform == "win32":
        pytest.skip("needs a source checkout and a Unix C++ compiler")
    test = tmp_path / "check.cpp"
    test.write_text(
        """
#include "egmgpu_sha256.h"
#include <algorithm>
#include <iostream>
#include <vector>
int main() {
    std::vector<unsigned char> bytes(1 << 19);
    if (!std::cin.read(reinterpret_cast<char*>(bytes.data()), bytes.size())) return 1;
    std::size_t start, length, chunk;
    while (std::cin >> start >> length >> chunk) {
        easygraph::egmgpu::Sha256 hash;
        for (std::size_t i = 0; i < length; i += chunk)
            hash.update(bytes.data() + start + i, std::min(chunk, length - i));
        std::cout << hash.final_hex() << '\\n';
    }
}
""",
        encoding="utf-8",
    )
    exe = tmp_path / "check"
    subprocess.run(
        [
            compiler,
            "-O2",
            "-std=c++14",
            "-I",
            str(source),
            *(["-DEGGPU_SHA256_PORTABLE"] if portable else []),
            str(test),
            str(source / "egmgpu_sha256.cpp"),
            "-o",
            str(exe),
        ],
        check=True,
        timeout=120,
    )
    rng = random.Random(22)
    data = rng.getrandbits(8 * (1 << 19)).to_bytes(1 << 19, "big")
    expected, cases = [], []
    for size in (*range(256), 4095, 65536, 200003, 524160):
        start = rng.randrange(64)
        digest = hashlib.sha256(data[start : start + size]).hexdigest()
        for chunk in (1, 63, 64, 65, 512, 1 << 20):
            expected.append(digest)
            cases.append(f"{start} {size} {chunk}\n")
    result = subprocess.run(
        [str(exe)],
        input=data + "".join(cases).encode(),
        check=True,
        capture_output=True,
        timeout=30,
    )
    assert result.stdout.decode().splitlines() == expected
