"""A committed byte column can cross translation units built in different C++ modes."""

import os
import shutil
import subprocess
import sys

from pathlib import Path

import pytest


# Some Linux builds compile the bindings as C++11 and the runtime in a
# newer default dialect. A dynamically initialized local lookup table in
# one object can alias read-only storage in the other at link time.
READER = r"""
#include "egmgpu_weight_column.h"
using easygraph::egmgpu::WeightColumn;

extern "C" const double* NAME(const WeightColumn* column, unsigned index) {
    return &(*column)[index];
}
"""

MAIN = r"""
#include "egmgpu_weight_column.h"
#include <cassert>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>
using easygraph::egmgpu::WeightColumn;
extern "C" const double* older(const WeightColumn*, unsigned);
extern "C" const double* newer(const WeightColumn*, unsigned);

int main() {
    std::vector<std::uint8_t> bytes(256);
    for (unsigned i=0; i<bytes.size(); ++i) bytes[i]=i;
    const auto base=WeightColumn::from_bytes(std::move(bytes));
    std::vector<std::thread> readers;
    for (unsigned worker=0; worker<4; ++worker) {
        readers.emplace_back([&,worker] {
            for (unsigned i=0; i<256; ++i) {
                const double value=i;
                auto reader=worker%2 ? older : newer;
                const auto* before=reader(&base,i);
                auto version=base;
                const double replacement=i ? .125 : -0.;
                version.apply({static_cast<int>(i)}, {replacement}, true);
                assert(!std::memcmp(before,&value,sizeof(double)));
                for (auto f : {older,newer})
                    assert(!std::memcmp(f(&version,i),&replacement,sizeof(double)));
                version.apply({static_cast<int>(i)},{value},true);
                assert(version.shares_with(base));
                assert(*reader(&version,i)==value);
            }
        });
    }
    for (auto& t:readers) t.join();
}
"""


def test_mixed_dialect_byte_readers(tmp_path):
    header = Path("cpp_easygraph/runtime/egmgpu_weight_column.h")
    root = next((p for p in Path(__file__).parents if (p / header).is_file()), None)
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if root is None or compiler is None or sys.platform == "win32":
        pytest.skip("needs a source checkout and a Unix C++ compiler")

    def run(*args):
        subprocess.run(args, cwd=tmp_path, check=True, timeout=60)

    for name, dialect in (("older", "11"), ("newer", "17"), ("main", "11")):
        (tmp_path / (name + ".cpp")).write_text(MAIN if name == "main" else READER)
        run(
            compiler,
            "-std=c++" + dialect,
            "-O2",
            "-pthread",
            "-fPIC",
            "-I",
            (root / header).parent,
            "-DNAME=" + name,
            "-c",
            name + ".cpp",
            "-o",
            name + ".o",
        )
    for first, second in (("older", "newer"), ("newer", "older")):
        run(compiler, first + ".o", second + ".o", "main.o", "-pthread", "-o", "reader")
        run(str(tmp_path / "reader"))
