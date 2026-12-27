"""Offline archive and installation checks. No CUDA, package install or network."""

import base64
import hashlib
import io
import json
import os
import shlex
import struct
import sys
import tarfile
import tempfile
import unittest

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[2]
with patch.object(sys, "path", [str(ROOT), *sys.path]):
    from scripts import build_cuda_wheel as cuda


def fatbin(*sms):
    records = b"".join(
        struct.pack("<HHIQ12xI8s", 2, 257, 32, 8, sm, b"cubin") for sm in sms
    )
    return struct.pack("<IHHQ", 0xBA55ED50, 1, 16, len(records)) + records


def elf(payload=b"cpu"):
    header = bytearray(128)
    struct.pack_into("<7s9xHH", header, 0, b"\x7fELF\x02\x01\x01", 3, 62)
    struct.pack_into("<Q10xHH", header, 40, 64, 64, 1)
    struct.pack_into("<IIQQQQ", header, 64, 0, 1, 0, 0, 128, len(payload))
    return bytes(header) + payload


def write_wheel(path, data, info):
    record = info + "RECORD"
    rows = []
    with ZipFile(path, "w") as wheel:
        for name, raw in data.items():
            if raw is not None and name != record:
                wheel.writestr(name, raw)
                digest = (
                    base64.urlsafe_b64encode(hashlib.sha256(raw).digest())
                    .decode()
                    .rstrip("=")
                )
                rows.append(f"{name},sha256={digest},{len(raw)}\n")
        wheel.writestr(record, data.get(record, "".join(rows) + record + ",,\n"))
    return path


class CudaWheelTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.work = self.root / "work space"
        self.work.mkdir()
        self.output = self.root / "native"
        self.ext = "cpp_easygraph.cpython-test-linux-gnu.so"
        self.meta = b"Name: Python-EasyGraph\nVersion: 1.7.0\n"
        self.package = {
            "easygraph/__init__.py": b"module",
            "easygraph/gpu/session.py": b"session",
            "easygraph/_version.py": b"version",
            "easygraph/_torch_compatibility.json": b"{}",
        }
        path = self.root / (cuda.BASE + ".tar.gz")
        with tarfile.open(path, "w:gz") as archive:
            data = {
                **self.package,
                "PKG-INFO": self.meta,
                "LICENSE": b"license",
                cuda.SMOKE: b"smoke",
                cuda.BUNDLED: b"bundled",
                cuda.NATIVE: b"native",
                cuda.JOURNAL: b"arena",
                "easygraph/functions/structural_holes/tests/test_NOBE.py": b"sdist",
            }
            for name, content in data.items():
                info = tarfile.TarInfo(cuda.BASE + "/" + name)
                info.size = len(content)
                archive.addfile(info, io.BytesIO(content))
        self.source = cuda.stage_source(path, cuda.sha256(path), self.work)
        suffix = patch.object(cuda, "EXTENSION", self.ext)
        suffix.start()
        self.addCleanup(suffix.stop)
        cp = "cp%d%d" % sys.version_info[:2]
        self.tag = f"{cp}-{cp}-linux_{cuda.platform.machine()}"
        self.build = "1cu128sm80sm89"
        self.archs = ["80", "89"]
        self.counts = {self.ext: 21, **dict.fromkeys(cuda.GPU_FILES, 1)}

    def wheel(self, directory, cpu=None, **changes):
        version = cpu or "1.7.0"
        base = f"python_easygraph-{version}"
        info = base + ".dist-info/"
        build = "" if cpu else self.build + "-"
        tag = f"Tag: {self.tag}\nRoot-Is-Purelib: false\n"
        data = {
            **self.package,
            self.ext: elf(),
            info + "licenses/LICENSE": b"license",
            info + "METADATA": self.meta.replace(b"1.7.0", version.encode()),
        }
        if not cpu:
            tag += f"Build: {self.build}\n"
            block = fatbin(80, 89)
            data.update(
                {name: elf(block * count) for name, count in self.counts.items()}
            )
            data[cuda.GPU_FILES[2]] = block
        data[info + "WHEEL"] = tag.encode()
        return write_wheel(
            directory / f"{base}-{build}{self.tag}.whl", {**data, **changes}, info
        )

    def test_wrong_archive_and_ambiguous_architectures(self):
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            cuda.stage_source(self.source, "0" * 64, self.root)
        for arg in ("", "native", "all", "8.9", "89;89", "80;89-virtual", "89 -DX=1"):
            with self.subTest(arg=arg), self.assertRaises(ValueError):
                cuda.architectures(arg)
        self.assertEqual(cuda.architectures("100;89"), ["89", "100"])

    def test_missing_last_cubin_or_session_even_with_fresh_record(self):
        for name, value, message in (
            (self.ext, elf(fatbin(80, 89) * 20 + fatbin(80)), "container 21"),
            (cuda.GPU_FILES[2], fatbin(80, 80) + fatbin(89, 89), "container 1"),
            ("easygraph/gpu/session.py", None, "session.py"),
            (cuda.INFO + "licenses/LICENSE", None, "LICENSE"),
            (cuda.INFO + "RECORD", b"", "Missing RECORD"),
            (
                cuda.INFO + "RECORD",
                b"easygraph/gpu/session.py,sha256=bad,7\n",
                "Invalid RECORD",
            ),
        ):
            path = self.wheel(self.work, **{name: value})
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, message):
                cuda.check_wheel(path, self.build, self.source, self.archs)

    def test_previous_digest_and_sources_checked_before_install(self):
        cpu = self.wheel(self.root, cpu="1.7.0", **{"easygraph/gpu/session.py": b"old"})
        for digest, message in (
            ("0" * 64, "SHA-256"),
            (cuda.sha256(cpu), "session.py"),
        ):
            with patch.object(cuda.subprocess, "run") as run, self.assertRaisesRegex(
                ValueError, message
            ):
                cuda.verify(self.source, self.work, self.output, cpu, digest, "0" * 64)
            run.assert_not_called()

    def test_reject_mixed_payload_wrong_tags_and_missing_binaries(self):
        for name, value in [
            (self.ext, None),
            (cuda.GPU_FILES[0], b""),
            (cuda.GPU_FILES[1], None),
            (cuda.GPU_FILES[2], None),
            ("libeggpu_native_bfs.so", b"old"),
            (cuda.INFO + "entry_points.txt", b"old"),
            ("easygraph/__init__.py", b"previous"),
            (cuda.INFO + "WHEEL", b"Tag: wrong"),
        ]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                path = self.wheel(self.work, **{name: value})
                cuda.check_wheel(path, self.build, self.source, self.archs)

    def test_requested_targets_reach_all_four_binaries(self):
        nvcc = self.root / "nvcc"
        nvcc.touch()
        (self.root / "cuobjdump").touch()
        raw = self.work / "before.whl"

        def fake_build(command, *, cwd, env, check):
            self.assertEqual(cwd, self.work)
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
            self.assertEqual(env["EASYGRAPH_ENABLE_GPU"], "ON")
            self.assertIn(
                "-DCMAKE_CUDA_ARCHITECTURES=80-real;89-real",
                shlex.split(env["CMAKE_ARGS"]),
            )
            if "pip" in command:
                self.assertEqual(command[-1], self.source)
                self.assertIn("--no-cache-dir", command)
                self.assertIn("--no-index", command)
                self.assertIn("--no-build-isolation", command)
                self.assertNotIn("PIP_FIND_LINKS", env)
                raw.touch()
            else:
                self.assertIn(self.build, command)
                raw.unlink()
                self.wheel(self.work)

        listing = "ELF file 1: x.1.sm_80.cubin\nELF file 2: x.2.sm_89.cubin\n"
        replies = [
            "Cuda compilation tools, release 12.8, V12.8.61",
            "sm_80\nsm_89",
            "cmake version 3.27.0",
        ]
        with patch.object(cuda.shutil, "which", return_value=str(nvcc)), patch.object(
            cuda.subprocess, "run"
        ) as run, patch.object(
            cuda.subprocess, "check_output", side_effect=replies
        ), self.assertRaisesRegex(
            ValueError, "cannot compile sm_90"
        ):
            cuda.build(self.source, self.work, self.output, ["90"])
        run.assert_not_called()
        self.assertFalse(self.output.exists())
        with patch.object(cuda.shutil, "which", return_value=str(nvcc)), patch(
            "builtins.print"
        ), patch.object(cuda.subprocess, "run", side_effect=fake_build), patch.object(
            cuda.subprocess, "check_output"
        ) as output:
            output.side_effect = replies + [listing * 20 + listing.splitlines()[0]]
            with self.assertRaisesRegex(ValueError, "Incomplete cuobjdump"):
                cuda.build(self.source, self.work, self.output, self.archs)
            self.assertFalse(self.output.exists())
            (self.work / f"{cuda.BASE}-{self.build}-{self.tag}.whl").unlink()
            output.side_effect = replies + [listing * 21] + [listing] * 3
            cuda.build(self.source, self.work, self.output, self.archs)
        record = json.loads((self.output / "build.json").read_text())
        self.assertEqual(record["containers"], self.counts)

    def prepare_build(self):
        self.output.mkdir()
        wheel = self.wheel(self.output)
        record = dict(
            sdist_sha256=cuda.sha256(self.source),
            wheel=wheel.name,
            wheel_sha256=cuda.sha256(wheel),
            cuda="12.8",
            archs=["80", "89"],
            containers=self.counts,
        )
        receipt = self.output / "build.json"
        receipt.write_text(json.dumps(record))
        return wheel, record, cuda.sha256(receipt)

    def test_changed_wheel_and_matching_receipt_rejected_before_install(self):
        cpu = self.wheel(self.root, cpu="1.7.0")
        wheel, record, digest = self.prepare_build()
        counts = dict(self.counts, **{self.ext: 20})
        self.wheel(self.output, **{self.ext: elf(fatbin(80, 89) * 20)})
        record.update(wheel_sha256=cuda.sha256(wheel), containers=counts)
        (self.output / "build.json").write_text(json.dumps(record))
        with patch.object(cuda.subprocess, "run") as run, self.assertRaisesRegex(
            ValueError, "build.json"
        ):
            cuda.verify(
                self.source, self.work, self.output, cpu, cuda.sha256(cpu), digest
            )
        run.assert_not_called()

    def test_bundle_fallback_or_wrong_device_cannot_pass(self):
        cpu = self.wheel(self.root, cpu="1.7.0")
        _, _, digest = self.prepare_build()
        report = self.root / "report.json"
        for change in (
            dict(bundled=14),
            dict(symbols=14),
            dict(checks=89),
            dict(device=1),
        ):
            bundle = dict(device=0, symbols=15, bundled=15, checks=90)
            bundle.update(change)
            with self.subTest(change=change), patch.object(
                cuda.subprocess, "run"
            ), patch.object(
                cuda.subprocess, "check_output", return_value=json.dumps(bundle)
            ), self.assertRaisesRegex(
                ValueError, "bundled path"
            ):
                cuda.verify(
                    self.source,
                    self.work,
                    self.output,
                    cpu,
                    cuda.sha256(cpu),
                    digest,
                    0,
                    report,
                    [self.root],
                )
            self.assertFalse(report.exists())

    def test_replacement_and_upgrade_are_independent_of_builder(self):
        wheel, record, digest = self.prepare_build()
        (self.work / "arena.json").write_text('{"status":"PASS_GPU_SEMANTICS"}')
        (self.work / "device.json").write_text('{"device_id":1}')
        bundle = dict(device=1, symbols=15, bundled=15, checks=90)
        staged = self.work / wheel.name
        for version, device in (
            ("1.7.0", 1),
            ("1.6.3", None),
            ("1.6.3+eggpu.36", None),
        ):
            cpu = self.wheel(self.root, cpu=version)
            report = self.root / (version + ".json")
            replies = [json.dumps(bundle), "/venv/lib"]
            with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="4,3"), patch(
                "builtins.print"
            ), patch.object(cuda.subprocess, "run") as run, patch.object(
                cuda.subprocess, "check_output", side_effect=replies
            ) as output:
                cuda.verify(
                    self.source,
                    self.work,
                    self.output,
                    cpu,
                    cuda.sha256(cpu),
                    digest,
                    device,
                    report,
                    [self.root],
                )
            result = json.loads(report.read_text())
            self.assertEqual(result["from_sha256"], cuda.sha256(cpu))
            self.assertEqual(result["build_sha256"], digest)
            self.assertEqual(result["build"], record)
            commands = [call.args[0] for call in run.call_args_list]
            self.assertIn("venv", commands[0])
            self.assertEqual(sum(cmd[-2:] == ["pip", "check"] for cmd in commands), 2)
            first, second = [cmd for cmd in commands if "install" in cmd]
            for cmd in (first, second):
                self.assertIn("--no-index", cmd)
                self.assertIn("--find-links", cmd)
            if version == "1.7.0":
                self.assertEqual(first[-1], str(self.work / cpu.name) + "[cuda12]")
                self.assertEqual(
                    second[-3:], ["--force-reinstall", "--no-deps", staged]
                )
                probe = output.call_args_list[0]
                self.assertEqual(
                    probe.args[0],
                    [
                        self.work / "venv/bin/python",
                        "-IB",
                        self.work / "checks" / cuda.BUNDLED,
                        "--devices",
                        "1",
                        "--require-bundle",
                    ],
                )
                self.assertEqual(probe.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "4,3")
                self.assertEqual(result["bundled_paths"], bundle)
                self.assertEqual(result["arena"]["status"], "PASS_GPU_SEMANTICS")
                self.assertIn(self.work / "checks" / cuda.NATIVE, commands[-4])
                self.assertIn(self.work / "checks" / cuda.JOURNAL, commands[-3])
                self.assertEqual(
                    run.call_args_list[-3].kwargs["env"]["CUDA_VISIBLE_DEVICES"], "4,3"
                )
            else:
                output.assert_not_called()
                self.assertNotIn("bundled_paths", result)
                self.assertEqual(second[-2:], ["--upgrade", str(staged) + "[cuda12]"])
                self.assertEqual(commands[-3][-1], self.work / "checks" / cuda.SMOKE)
                self.assertIsNone(result["device"])
            self.assertIn("uninstall", commands[-2])
        wheel.write_bytes(b"changed")
        with patch.object(cuda.subprocess, "run") as run, self.assertRaisesRegex(
            ValueError, "SHA-256"
        ):
            cuda.verify(
                self.source, self.work, self.output, cpu, cuda.sha256(cpu), digest
            )
        run.assert_not_called()

    def test_v56_launchers_must_disappear_on_upgrade(self):
        site = self.work / "site-packages"
        scripts = self.work / "bin"
        site.mkdir()
        scripts.mkdir()
        files = (site / "_eggpu_console.py", scripts / "EGGPU", scripts / "mygpu")
        with patch.object(sys, "prefix", str(self.work)):
            for path in files:
                path.touch()
            cuda.check_launchers(site, "1.6.3+eggpu.36")
            for path in files:
                with self.subTest(path=path), self.assertRaisesRegex(
                    ValueError, path.name
                ):
                    cuda.check_launchers(site, "1.7.0")
                path.unlink()
            cuda.check_launchers(site, "1.7.0")

    def test_stale_installed_extension_rejected_even_with_correct_version(self):
        wheel = self.wheel(self.work)
        site = self.work / "site-packages"
        with ZipFile(wheel) as archive:
            archive.extractall(site)
        (site / self.ext).write_bytes(b"previous CPU binary")
        modules = {
            "cpp_easygraph": SimpleNamespace(__file__=str(site / self.ext)),
            "easygraph": SimpleNamespace(__file__=str(site / "easygraph/__init__.py")),
        }
        with patch.object(sys, "prefix", str(self.work)), patch.dict(
            sys.modules, modules
        ), patch.object(sys, "path", [str(site), *sys.path]), self.assertRaisesRegex(
            ValueError, "Stale file cpp_easygraph"
        ):
            cuda.installed(wheel, "12")
