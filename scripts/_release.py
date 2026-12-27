"""Validate the separate cibuildwheel artifacts before staging any PyPI files."""

import hashlib
import json
import os
import re
import runpy
import shutil
import tarfile

from configparser import ConfigParser
from email.parser import BytesParser
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen
from zipfile import ZipFile

from packaging.tags import parse_tag
from packaging.utils import parse_sdist_filename
from packaging.utils import parse_wheel_filename

from scripts.build_cuda_wheel import check_cpu
from scripts.wheel_smoke import POLICY
from scripts.wheel_smoke import RESOURCES
from scripts.wheel_smoke import ROOT
from scripts.wheel_smoke import check_files
from scripts.wheel_smoke import check_metadata


# Match auto64 on the four runners and the legacy musllinux skip in pyproject.toml.
CPYTHON = {f"cp3{minor}" for minor in range(8, 16)}
TARGETS = {
    "cibw-wheels-ubuntu-latest": {
        "manylinux": CPYTHON,
        "musllinux": {"cp314", "cp315"},
    },
    "cibw-wheels-windows-latest": {"win_amd64": CPYTHON},
    "cibw-wheels-macos-15": {"macosx_arm64": CPYTHON},
    "cibw-wheels-macos-15-intel": {"macosx_x86_64": CPYTHON},
}
# The native CUDA build also needs these sources. The packaged Arena
# libraries use their own device_delta_shared.cuh in RESOURCES.
SDIST_RESOURCES = RESOURCES | {
    "scripts/build_cuda_wheel.py",
    "scripts/gpu/verify_bundled_paths.py",
    "scripts/wheel_smoke.py",
    "examples/eggpu_continuous.py",
    "tests/gpu/qualify_capability_route.py",
    "gpu_easygraph/CMakeLists.txt",
    "gpu_easygraph/gpu_easygraph.h",
    "gpu_easygraph/common/adaptive_transfer_policy.h",
    "gpu_easygraph/common/buffer_cache.h",
    "gpu_easygraph/common/common.h",
    "gpu_easygraph/common/device_graph_cache.h",
    "gpu_easygraph/common/err.h",
    "gpu_easygraph/compiled/frontiers.cu",
    "gpu_easygraph/compiled/rank_case.cuh",
    "gpu_easygraph/functions/basic/cluster.cuh",
    "gpu_easygraph/functions/basic/triangle_count.cuh",
    "gpu_easygraph/functions/centrality/betweenness_centrality.cuh",
    "gpu_easygraph/functions/centrality/closeness_centrality.cuh",
    "gpu_easygraph/functions/centrality/pagerank.cuh",
    "gpu_easygraph/functions/centrality/source_rows.cuh",
    "gpu_easygraph/functions/centrality/weighted_rows.cuh",
    "gpu_easygraph/functions/components/connected.cuh",
    "gpu_easygraph/functions/core/k_core.cuh",
    "gpu_easygraph/functions/partitioned/bfs_partitioned.cuh",
    "gpu_easygraph/functions/partitioned/pagerank_partitioned.cuh",
    "gpu_easygraph/functions/partitioned/single_owner_sssp.cuh",
    "gpu_easygraph/functions/partitioned/sssp_partitioned.cuh",
    "gpu_easygraph/functions/partitioned/structural_holes_partitioned.cuh",
    "gpu_easygraph/functions/partitioned/wcc_partitioned.cuh",
    "gpu_easygraph/functions/path/bellman_cycle.h",
    "gpu_easygraph/functions/path/mst.cuh",
    "gpu_easygraph/functions/path/sssp_dijkstra.cu",
    "gpu_easygraph/functions/path/sssp_dijkstra.cuh",
    "gpu_easygraph/functions/structural_holes/projection.cuh",
    "gpu_easygraph/runtime/compact_kernels.cuh",
    "gpu_easygraph/runtime/compact_metrics.cuh",
    "gpu_easygraph/runtime/compact_pair.cuh",
    "gpu_easygraph/runtime/compact_projection.cuh",
    "gpu_easygraph/runtime/compact_validation.cuh",
}


def platform_family(tag):
    if re.fullmatch(r"manylinux(1|2010|2014|_\d+_\d+)_x86_64", tag):
        return "manylinux"
    if re.fullmatch(r"musllinux_\d+_\d+_x86_64", tag):
        return "musllinux"
    if re.fullmatch(r"macosx_\d+_\d+_(arm64|x86_64)", tag):
        return "macosx_" + tag.split("_", 3)[3]
    if tag == "win_amd64":
        return tag
    raise ValueError(f"Unexpected platform tag: {tag}")


def wheel_target(path, version):
    name, release, build, tags = parse_wheel_filename(path.name)
    if name != "python-easygraph" or str(release) != version or build:
        raise ValueError(f"Unexpected wheel: {path.name}")
    # Compressed manylinux compatibility tags must describe a single target.
    targets = {(platform_family(t.platform), t.interpreter) for t in tags}
    if len(targets) != 1 or any(t.abi != t.interpreter for t in tags):
        raise ValueError(f"Unexpected interpreter or ABI: {path.name}")
    target = targets.pop()

    info = path.name.split("-", 2)[0] + "-" + version + ".dist-info/"
    with ZipFile(path) as wheel:
        files = wheel.namelist()
        check_files(files, lambda name: wheel.getinfo(name).file_size)
        if info + "entry_points.txt" in files:
            entries = ConfigParser()
            entries.read_string(wheel.read(info + "entry_points.txt").decode())
            if {"console_scripts", "gui_scripts"}.intersection(entries):
                raise ValueError(f"Unexpected script entry points: {path.name}")
        check_metadata(BytesParser().parsebytes(wheel.read(info + "METADATA")), version)
        metadata = BytesParser().parsebytes(wheel.read(info + "WHEEL"))
        # Repair or retagging can remove a private build tag without changing CUDA code.
        check_cpu(wheel, metadata, linux=target[0] in ("manylinux", "musllinux"))
        labels = metadata.get_all("Tag", [])
        if tags != {tag for label in labels for tag in parse_tag(label)}:
            raise ValueError(f"Wheel tags disagree with filename: {path.name}")
        if json.loads(wheel.read(POLICY)) != json.loads((ROOT / POLICY).read_bytes()):
            raise ValueError(f"Different PyTorch policy: {path.name}")
    return target


def validate(incoming, version):
    if {item.name for item in incoming.iterdir()} != set(TARGETS) | {"cibw-sdist"}:
        raise ValueError("Missing or unexpected platform artifacts")
    sources = list((incoming / "cibw-sdist").iterdir())
    if len(sources) != 1 or not sources[0].name.endswith(".tar.gz"):
        raise ValueError("Expected exactly one .tar.gz source distribution")
    source = sources[0]
    name, release = parse_sdist_filename(source.name)
    if name != "python-easygraph" or str(release) != version:
        raise ValueError(f"Unexpected sdist: {source.name}")
    with tarfile.open(source, "r:gz") as archive:
        prefix = source.name[:-7] + "/"
        sizes = {
            item.name[len(prefix) :]: item.size if item.isfile() else 0
            for item in archive
            if item.name.startswith(prefix)
        }
        check_files(sizes, sizes.get, SDIST_RESOURCES)
        metadata = archive.extractfile(prefix + "PKG-INFO")
        check_metadata(BytesParser().parse(metadata), version)

    files = [source]
    for artifact, platforms in TARGETS.items():
        expected = {(p, cp) for p, versions in platforms.items() for cp in versions}
        for wheel in sorted((incoming / artifact).iterdir()):
            target = wheel_target(wheel, version)
            if target not in expected:
                raise ValueError(
                    f"Unexpected or duplicate wheel in {artifact}: {wheel.name}"
                )
            expected.remove(target)
            files.append(wheel)
        if expected:
            raise ValueError(f"Missing wheels in {artifact}: {sorted(expected)}")
    return files


def pending_uploads(files, version):
    """Allow a retry only if PyPI already has a byte-identical subset."""
    try:
        with urlopen(
            f"https://pypi.org/pypi/Python-EasyGraph/{version}/json", timeout=30
        ) as response:
            release = json.load(response)
    except HTTPError as error:
        if error.code == 404:
            return files
        raise

    if release["info"]["version"] != version:
        raise ValueError("PyPI returned a different release")
    pending = {path.name: path for path in files}
    for remote in release["urls"]:
        name = remote["filename"]
        path = pending.pop(name, None)
        if path is None:
            raise ValueError(f"Unexpected file on PyPI: {name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != remote["digests"]["sha256"]:
            raise ValueError(f"SHA-256 mismatch on PyPI: {name}")
    return list(pending.values())


if __name__ == "__main__":
    version = runpy.run_path(str(ROOT / "easygraph/_version.py"))["__version__"]
    if version != os.environ["PYPI_VERSION"]:
        raise SystemExit(f"Checkout version {version} does not match the PyPI release")
    files = validate(Path("incoming"), version)
    if os.environ.get("CHECK_PYPI") == "yes":
        files = pending_uploads(files, version)
        if not files:
            print("All files already match PyPI")
    output = Path("dist")
    output.mkdir()
    for path in files:
        print(path.name)
        shutil.copyfile(path, output / path.name)
