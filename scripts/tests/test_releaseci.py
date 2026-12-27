"""Offline checks for release archives, installed resources and upload retries."""

import hashlib
import io
import json
import os
import runpy
import sys
import tarfile
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from zipfile import ZipFile


# The isolated installed-package tests still need the checkout's release tools.
ROOT = Path(__file__).resolve().parents[2]
with patch.object(sys, "path", [str(ROOT), *sys.path]):
    from scripts import _release
    from scripts import wheel_smoke
    from scripts.tests.test_cuda_wheel import elf
    from scripts.tests.test_cuda_wheel import fatbin


VERSION = runpy.run_path(str(ROOT / "easygraph/_version.py"))["__version__"]
BASE = "python_easygraph-" + VERSION
CUDA12 = (
    'Requires-Dist: cupy-cuda12x>=13; python_version >= "3.10" and extra == "cuda12"\n'
)
CUDA13 = (
    'Requires-Dist: cupy-cuda13x>=13.6; python_version >= "3.10" and extra =='
    ' "cuda13"\n'
)
METADATA = (
    f"Name: Python-EasyGraph\nVersion: {VERSION}\nRequires-Python: <3.16,>=3.8\n"
    "Provides-Extra: cuda12\nProvides-Extra: cuda13\nProvides-Extra: torch\n"
    'Requires-Dist: nvidia-ml-py>=12.535.77; extra == "cuda12" or extra == "cuda13"\n'
    f"{CUDA12}{CUDA13}"
)
# Independent of the validator's manifest, including the shared Arena header.
KERNELS = """
bit_closeness bounded_paths brandes buckets buckets_pack centrality centrality_frontier
components components_small ego forest frontier path_merge peeling rank_delta rank_exchange
rank_prepare rank_projection rank_rows resident_rank reverse_pairs row_pieces strong
transpose triangles union
""".split()
DATA = {
    **{f"easygraph/gpu/_{name}.cuh": b"kernel" for name in KERNELS},
    "easygraph/gpu/_arena/native/native_bridge.cu": b"bridge",
    "easygraph/gpu/_arena/native/device_delta_ieee_v3.cu": b"delta",
    "easygraph/gpu/_arena/native/device_delta_shared.cuh": b"shared",
    "easygraph/gpu/session.py": b"session",
    "easygraph/gpu/_csr_archive.py": b"archive",
    "easygraph/gpu/_sssp_policy.py": b"policy",
    "easygraph/datasets/samples/blogcatalog.mat": b"sample",
    wheel_smoke.POLICY: (ROOT / wheel_smoke.POLICY).read_bytes(),
}
NATIVE = """
CMakeLists.txt gpu_easygraph.h compiled/frontiers.cu
common/adaptive_transfer_policy.h common/buffer_cache.h common/common.h
common/device_graph_cache.h common/err.h compiled/rank_case.cuh
functions/basic/cluster.cuh functions/basic/triangle_count.cuh
functions/centrality/betweenness_centrality.cuh functions/centrality/closeness_centrality.cuh
functions/centrality/pagerank.cuh functions/centrality/source_rows.cuh
functions/centrality/weighted_rows.cuh functions/components/connected.cuh
functions/core/k_core.cuh functions/partitioned/bfs_partitioned.cuh
functions/partitioned/pagerank_partitioned.cuh functions/partitioned/single_owner_sssp.cuh
functions/partitioned/sssp_partitioned.cuh functions/partitioned/structural_holes_partitioned.cuh
functions/partitioned/wcc_partitioned.cuh functions/path/bellman_cycle.h
functions/path/sssp_dijkstra.cu functions/path/sssp_dijkstra.cuh functions/path/mst.cuh
functions/structural_holes/projection.cuh runtime/compact_kernels.cuh
runtime/compact_metrics.cuh runtime/compact_pair.cuh runtime/compact_projection.cuh
runtime/compact_validation.cuh
""".split()
SOURCE_DATA = {
    **DATA,
    **{f"gpu_easygraph/{name}": b"native" for name in NATIVE},
    "scripts/build_cuda_wheel.py": b"builder",
    "scripts/gpu/verify_bundled_paths.py": b"bundle",
    "scripts/wheel_smoke.py": b"smoke",
    "examples/eggpu_continuous.py": b"snapshot",
    "tests/gpu/qualify_capability_route.py": b"arena",
}


def wheel(directory, tag="cp312-cp312-win_amd64", metadata=METADATA, files=DATA):
    path = directory / f"{BASE}-{tag}.whl"
    if "linux" in tag:
        files = {"cpp_easygraph.so": elf(), **files}
    with ZipFile(path, "w") as archive:
        archive.writestr(BASE + ".dist-info/METADATA", metadata)
        archive.writestr(BASE + ".dist-info/WHEEL", f"Tag: {tag}\n")
        for name, data in files.items():
            archive.writestr(name, data)
    return path


def sdist(directory, files=SOURCE_DATA):
    with tarfile.open(directory / (BASE + ".tar.gz"), "w:gz") as archive:
        for name, data in {**files, "PKG-INFO": METADATA.encode()}.items():
            info = tarfile.TarInfo(BASE + "/" + name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def make_release(self):
        source = self.root / "cibw-sdist"
        source.mkdir()
        sdist(source)
        for runner, platform in [
            ("ubuntu-latest", "manylinux_2_17_x86_64.manylinux2014_x86_64"),
            ("macos-15", "macosx_11_0_arm64"),
            ("macos-15-intel", "macosx_10_13_x86_64"),
            ("windows-latest", "win_amd64"),
        ]:
            for minor in range(8, 16):
                folder = self.root / f"cibw-wheels-{runner}-cp3{minor}"
                folder.mkdir()
                abi = f"cp3{minor}-cp3{minor}-"
                wheel(folder, abi + platform)
                if runner == "ubuntu-latest" and minor >= 14:
                    wheel(folder, abi + "musllinux_1_2_x86_64")

    def test_linux_shard_requires_both_libc_families(self):
        self.make_release()
        linux = self.root / "cibw-wheels-ubuntu-latest-cp315"
        (linux / f"{BASE}-cp315-cp315-musllinux_1_2_x86_64.whl").unlink()
        with self.assertRaisesRegex(ValueError, "Missing wheels.*musllinux"):
            _release.validate(self.root, VERSION)
        wheel(linux, "cp315-cp315-manylinux_2_28_x86_64")
        with self.assertRaisesRegex(ValueError, "Unexpected or duplicate wheel"):
            _release.validate(self.root, VERSION)

    def test_swapped_interpreter_artifacts_are_rejected(self):
        self.make_release()
        windows = self.root / "cibw-wheels-windows-latest-cp312"
        other = self.root / "cibw-wheels-windows-latest-cp313"
        windows.rename(self.root / "tmp")
        other.rename(windows)
        (self.root / "tmp").rename(other)
        with self.assertRaisesRegex(ValueError, "Unexpected or duplicate wheel"):
            _release.validate(self.root, VERSION)

    def test_release_requires_every_runner_and_abi(self):
        self.make_release()
        self.assertEqual(len(_release.validate(self.root, VERSION)), 35)
        windows = self.root / "cibw-wheels-windows-latest-cp312"
        (windows / (BASE + "-cp312-cp312-win_amd64.whl")).unlink()
        with self.assertRaisesRegex(ValueError, "cp312"):
            _release.validate(self.root, VERSION)
        wheel(windows, metadata=METADATA.replace(VERSION, VERSION + ".1"))
        with self.assertRaisesRegex(ValueError, "Expected .*found"):
            _release.validate(self.root, VERSION)
        windows.rename(self.root / "wrong-runner")
        with self.assertRaisesRegex(ValueError, "platform artifacts"):
            _release.validate(self.root, VERSION)

    def test_sdist_rejects_missing_or_empty_resources(self):
        source = self.root / "cibw-sdist"
        source.mkdir()
        for runner in _release.TARGETS:
            (self.root / runner).mkdir()
        for name in SOURCE_DATA:
            files = dict(SOURCE_DATA)
            del files[name]
            for case in ("missing", "empty"):
                with self.subTest(resource=name, case=case):
                    sdist(source, files)
                    with self.assertRaisesRegex(ValueError, name):
                        _release.validate(self.root, VERSION)
                files[name] = b""

    def test_wheel_rejects_missing_or_empty_resources(self):
        for name in DATA:
            files = dict(DATA)
            del files[name]
            for case in ("missing", "empty"):
                with self.subTest(resource=name, case=case):
                    with self.assertRaisesRegex(ValueError, name):
                        _release.wheel_target(wheel(self.root, files=files), VERSION)
                files[name] = b""

    def test_installed_missing_or_empty_resources_even_when_listed(self):
        with ZipFile(wheel(self.root)) as archive:
            archive.extractall(self.root)
        record = self.root / (BASE + ".dist-info/RECORD")
        record.write_text(
            "".join(f"{name},,{len(data)}\n" for name, data in DATA.items())
        )
        search_path = [str(self.root), *sys.path]
        with patch.object(sys, "path", search_path), patch.dict(os.environ):
            for name, content in DATA.items():
                path = self.root / name
                path.unlink()
                for case in ("missing", "empty"):
                    with self.subTest(resource=name, case=case):
                        with self.assertRaisesRegex(ValueError, name):
                            wheel_smoke.main()
                    path.touch()
                path.write_bytes(content)

    def test_wheel_rejects_renamed_abi_and_retired_entry_points(self):
        path = wheel(self.root)
        renamed = path.rename(self.root / (BASE + "-cp313-cp313-win_amd64.whl"))
        with self.assertRaisesRegex(ValueError, "tags disagree"):
            _release.wheel_target(renamed, VERSION)
        for path in (
            "easygraph/gpu/__main__.py",
            "easygraph/gpu/_graph_prompt.py",
            "easygraph/gpu/_profile_cli.py",
            "easygraph/gpu/_terminal.py",
            "easygraph/tests/test_releaseci.py",
        ):
            files = {**DATA, path: b"pass"}
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, path):
                _release.wheel_target(wheel(self.root, files=files), VERSION)
        files = dict(DATA)
        files[
            BASE + ".dist-info/entry_points.txt"
        ] = b"[console_scripts]\nold = old:main"
        with self.assertRaisesRegex(ValueError, "script entry points"):
            _release.wheel_target(wheel(self.root, files=files), VERSION)

    def test_retagged_native_artifacts_cannot_enter_cpu_matrix(self):
        for family in ("manylinux_2_35", "musllinux_1_2"):
            tag = f"cp314-cp314-{family}_x86_64"
            files = {**DATA, "cpp_easygraph.so": elf(fatbin(89))}
            with self.subTest(family=family), self.assertRaisesRegex(
                ValueError, "CUDA in cpp"
            ):
                _release.wheel_target(wheel(self.root, tag, files=files), VERSION)
        for name in (
            "easygraph/gpu/_frontiers.fatbin",
            "easygraph/gpu/_arena/lib/libeggpu_native_bfs.so",
            "easygraph/gpu/_arena/lib/libdevice_delta_ieee_v3.so",
        ):
            path = wheel(
                self.root,
                "cp312-cp312-manylinux_2_35_x86_64",
                files={**DATA, name: b"x"},
            )
            with self.subTest(name=name), self.assertRaisesRegex(
                ValueError, "native CUDA"
            ):
                _release.wheel_target(path, VERSION)

    def test_cuda_dependencies_follow_extra_and_python_markers(self):
        for metadata in (
            METADATA.replace(CUDA12, ""),
            METADATA.replace(CUDA13, ""),
            METADATA.replace("cuda12x", "cuda13x").replace(
                "cuda13x>=13.6", "cuda12x>=13.6"
            ),
            METADATA.replace(">=13.6", ">=13"),
            METADATA.replace("3.10", "3.9"),
            METADATA + "Requires-Dist: cupy\n",
        ):
            with self.subTest(metadata=metadata):
                with self.assertRaisesRegex(ValueError, "GPU"):
                    _release.wheel_target(wheel(self.root, metadata=metadata), VERSION)

    @patch.object(_release, "urlopen")
    def test_retry_requires_identical_published_subset(self, fetch):
        files = [wheel(self.root), wheel(self.root, "cp313-cp313-win_amd64")]

        def pending(published):
            response = {"info": {"version": VERSION}, "urls": published}
            fetch.return_value = io.BytesIO(json.dumps(response).encode())
            return _release.pending_uploads(files, VERSION)

        rows = [
            {
                "filename": p.name,
                "digests": {"sha256": hashlib.sha256(p.read_bytes()).hexdigest()},
            }
            for p in files
        ]
        self.assertEqual(pending(rows[:1]), files[1:])
        self.assertEqual(pending(rows), [])
        with self.assertRaisesRegex(ValueError, "Unexpected file"):
            pending([dict(rows[0], filename="other.whl")])
        files[0].write_bytes(b"different build")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            pending(rows[:1])

    @patch.object(_release, "urlopen")
    def test_only_absent_release_allows_fresh_upload(self, fetch):
        files = [wheel(self.root)]
        fetch.side_effect = HTTPError("", 404, "missing", {}, None)
        self.assertEqual(_release.pending_uploads(files, VERSION), files)
        fetch.side_effect = HTTPError("", 503, "unavailable", {}, None)
        with self.assertRaises(HTTPError):
            _release.pending_uploads(files, VERSION)

    def test_default_torch_policy_is_independent_of_installed_packages(self):
        policy = json.loads(DATA[wheel_smoke.POLICY])
        env = dict(
            python_version="3.12",
            platform_machine="x86_64",
            platform_system="Linux",
            sys_platform="linux",
            platform_python_implementation="CPython",
        )
        row = next(
            item
            for item in policy["support"]
            if item["target_id"] == "linux_x86_64" and item["python_version"] == "3.12"
        )
        minimum, maximum = "2.5.1", row["torch_version"]
        base = ["numpy>=1.23", "scipy", 'torch>=2.0; extra == "torch"']
        default = base + [f'torch>={minimum},<={maximum}; python_version == "3.12"']
        check = wheel_smoke.check_dependencies
        check(policy, default, env, "glibc", minimum + "+cpu")
        with self.assertRaisesRegex(ValueError, "Requires-Dist"):
            check(policy, base, env, "glibc", minimum)
        for installed in (None, "1.0"):
            with self.assertRaisesRegex(ValueError, "installed"):
                check(policy, default, env, "glibc", installed)
        check(policy, base, env, "musl", None)
        env.update(
            python_version="3.15", sys_platform="darwin", platform_system="Darwin"
        )
        check(policy, default, env, "glibc", None)
        with self.assertRaisesRegex(ValueError, "Unexpected default"):
            check(policy, default + ["torch"], env, "glibc", None)
