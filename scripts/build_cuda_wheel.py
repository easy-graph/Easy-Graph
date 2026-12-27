"""Build a private EasyGraph 1.7 Linux CUDA wheel or test an upgrade from a local wheel."""

import argparse
import base64
import csv
import hashlib
import io
import json
import os
import platform
import re
import shlex
import shutil
import struct
import subprocess
import sys
import sysconfig
import tarfile
import tempfile

from email.parser import BytesHeaderParser
from pathlib import Path
from zipfile import BadZipFile
from zipfile import ZipFile


BASE = "python_easygraph-1.7.0"
INFO = BASE + ".dist-info/"
EXTENSION = "cpp_easygraph" + sysconfig.get_config_var("EXT_SUFFIX")
ARENA = "easygraph/gpu/_arena/lib/"
GPU_FILES = (
    ARENA + "libeggpu_native_bfs.so",
    ARENA + "libdevice_delta_ieee_v3.so",
    "easygraph/gpu/_frontiers.fatbin",
)
SMOKE = "scripts/wheel_smoke.py"
BUNDLED = "scripts/gpu/verify_bundled_paths.py"
NATIVE = "examples/eggpu_continuous.py"
JOURNAL = "tests/gpu/qualify_capability_route.py"
# These two test directories lack __init__.py and are outside find_packages().
SOURCE_ONLY = (
    "easygraph/functions/hypergraph/centrality/tests/",
    "easygraph/functions/structural_holes/tests/",
)
FATBIN = b"\x50\xed\x55\xba"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def architectures(value):
    require(
        re.fullmatch(r"[1-9][0-9]{1,2}(;[1-9][0-9]{1,2})*", value),
        "Use numeric compute capabilities, e.g. '80;89' or '100'",
    )
    items = value.split(";")
    require(len(set(items)) == len(items), "Duplicate CUDA architecture")
    return sorted(items, key=int)


def stage(path, digest, work):
    target = work / path.name
    shutil.copyfile(path, target)
    require(sha256(target) == digest, f"Wrong SHA-256 for {path.name}")
    return target


def stage_source(path, digest, work):
    require(path.name == BASE + ".tar.gz", f"Expected {BASE}.tar.gz")
    source = stage(path, digest, work)
    # Use only the pinned archive, including its own tests. Never unpack over a checkout.
    with tarfile.open(source, "r:gz") as archive:

        def read(name):
            item = archive.getmember(BASE + "/" + name)
            require(item.isfile() and item.size, f"Missing or empty {name}")
            return archive.extractfile(item).read()

        check_metadata(read("PKG-INFO"))
        for name in ("easygraph/__init__.py", "easygraph/gpu/session.py"):
            read(name)
        for name in (
            SMOKE,
            BUNDLED,
            NATIVE,
            JOURNAL,
            "easygraph/_version.py",
            "easygraph/_torch_compatibility.json",
        ):
            target = work / "checks" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(read(name))
    return source


def check_metadata(data, version="1.7.0"):
    meta = BytesHeaderParser().parsebytes(data)
    require(
        meta.get_all("Name") == ["Python-EasyGraph"]
        and meta.get_all("Version") == [version],
        "Wrong EasyGraph distribution",
    )


def elf_fatbins(raw):
    """Read ELF64 little-endian PROGBITS sections without loading the extension."""
    require(
        len(raw) >= 64
        and raw[:7] == b"\x7fELF\x02\x01\x01"
        and struct.unpack_from("<H", raw, 16)[0] == 3,
        "Expected an ELF64 shared library",
    )
    (offset,) = struct.unpack_from("<Q", raw, 40)
    stride, count = struct.unpack_from("<HH", raw, 58)
    require(
        stride == 64 and count and 64 <= offset <= len(raw) - count * stride,
        "Bad ELF sections",
    )
    for pos in range(offset, offset + count * stride, stride):
        _, kind, _, _, start, size = struct.unpack_from("<IIQQQQ", raw, pos)
        if kind != 1:
            continue
        require(start + size <= len(raw), "Invalid ELF section bounds")
        if raw.startswith(FATBIN, start):
            require(size >= 16, "Bad CUDA section")
            yield raw[start : start + size]


def check_cpu(wheel, metadata, linux):
    files = wheel.namelist()
    private = {Path(n).name for n in GPU_FILES}
    require(
        not metadata.get_all("Build")
        and not any(n.rsplit("/", 1)[-1] in private for n in files),
        "Unexpected build tag or native CUDA payload",
    )
    if linux:
        extensions = [
            n for n in files if n.startswith("cpp_easygraph.") and n.endswith(".so")
        ]
        require(len(extensions) == 1, "Expected one cpp_easygraph extension")
        require(
            not any(elf_fatbins(wheel.read(extensions[0]))),
            "Native CUDA in cpp_easygraph",
        )


def containers(raw, archs, name):
    # Each translation unit needs its own machine image for every SM. Ignore PTX.
    pos = count = 0
    while pos < len(raw):
        require(pos + 16 <= len(raw), f"Truncated fatbin in {name}")
        magic, version, header, length = struct.unpack_from("<4sHHQ", raw, pos)
        pos += header
        end = pos + length
        require(
            (magic, version, header) == (FATBIN, 1, 16) and pos < end <= len(raw),
            f"Invalid fatbin in {name}",
        )
        count += 1
        found = []
        while pos < end:
            require(pos + 32 <= end, f"Short CUDA record in {name}")
            kind, _, head, size = struct.unpack_from("<HHIQ", raw, pos)
            require(
                kind in (1, 2) and head >= 32 and size and pos + head + size <= end,
                f"Invalid CUDA record in {name}",
            )
            if kind == 2:
                found.append(str(struct.unpack_from("<I", raw, pos + 28)[0]))
            pos += head + size
        require(
            sorted(found, key=int) == archs,
            f"{name} container {count} has SMs {found}, expected {archs}",
        )
    return count


def recorded_files(wheel, info):
    names = wheel.namelist()
    require(len(names) == len(set(names)), "Duplicate wheel entries")
    files = {n: wheel.read(n) for n in names if not n.endswith("/")}
    record = info + "RECORD"
    pending = set(files)
    require(record in files, "Missing RECORD")
    for name, digest, size in csv.reader(
        io.StringIO(files[record].decode()), strict=True
    ):
        require(name in pending, f"Unknown or duplicate RECORD entry {name}")
        pending.remove(name)
        raw = files[name]
        value = (
            base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).decode().rstrip("=")
        )
        expected = ("", "") if name == record else ("sha256=" + value, str(len(raw)))
        require((digest, size) == expected, f"Invalid RECORD for {name}")
    require(not pending, f"Missing RECORD entries {sorted(pending)}")
    return files


def check_sources(files, source, native):
    pending = set(files) - {
        EXTENSION,
        INFO + "WHEEL",
        INFO + "METADATA",
        INFO + "RECORD",
    }
    if native:
        pending.difference_update(GPU_FILES)
    else:
        # auditwheel adds a dependency manifest and shared libraries.
        pending.discard(INFO + "sboms/auditwheel.cdx.json")
        pending = {n for n in pending if not n.startswith("python_easygraph.libs/")}
    # Earlier setuptools placed the license files directly in .dist-info.
    licenses = INFO + "licenses/" if INFO + "licenses/LICENSE" in files else INFO
    mapped = {
        "LICENSE": licenses + "LICENSE",
        "NOTICE": licenses + "NOTICE",
        "Python_EasyGraph.egg-info/top_level.txt": INFO + "top_level.txt",
    }
    with tarfile.open(source, "r:gz") as archive:
        for item in archive:
            if not item.isfile() or not item.name.startswith(BASE + "/"):
                continue
            name = item.name[len(BASE) + 1 :]
            if name in mapped:
                name = mapped[name]
            elif not name.startswith("easygraph/") or name.startswith(SOURCE_ONLY):
                continue
            require(
                name in pending and files[name] == archive.extractfile(item).read(),
                f"Missing or different {name}",
            )
            pending.remove(name)
    require(not pending, f"Files absent from sdist: {sorted(pending)}")


def check_wheel(path, build, source, archs):
    cp = "cp%d%d" % sys.version_info[:2]
    tag = f"{cp}-{cp}-linux_{platform.machine()}"
    require(path.name == f"{BASE}-{build}-{tag}.whl", f"Unexpected wheel {path.name}")
    with ZipFile(path) as wheel:
        files = recorded_files(wheel, INFO)
    check_metadata(files[INFO + "METADATA"])
    meta = BytesHeaderParser().parsebytes(files[INFO + "WHEEL"])
    require(
        meta.get_all("Tag") == [tag]
        and meta.get_all("Build") == [build]
        and meta.get_all("Root-Is-Purelib") == ["false"],
        "Inconsistent WHEEL tags",
    )
    check_sources(files, source, native=True)
    counts = {}
    for name in (EXTENSION, *GPU_FILES):
        raw = files.get(name)
        require(raw, f"Missing or empty {name}")
        sections = [raw] if name.endswith(".fatbin") else elf_fatbins(raw)
        counts[name] = sum(containers(part, archs, name) for part in sections)
        require(counts[name], f"No CUDA images in {name}")
    return counts


def check_previous(path, source):
    require(
        path.name.lower().startswith("python_easygraph-") and path.suffix == ".whl",
        "Provide a local CPU wheel",
    )
    dist, version, _ = path.name.split("-", 2)
    require(version in ("1.6.3", "1.6.3+eggpu.36", "1.7.0"), "Unexpected CPU version")
    info = f"{dist}-{version}.dist-info/"
    with ZipFile(path) as wheel:
        files = recorded_files(wheel, info)
        check_metadata(files[info + "METADATA"], version)
        check_cpu(
            wheel, BytesHeaderParser().parsebytes(files[info + "WHEEL"]), linux=True
        )
    require(EXTENSION in files, f"CPU wheel lacks {EXTENSION}")
    if version == "1.7.0":
        check_sources(files, source, native=False)
    return version == "1.7.0"


def build_tag(cuda, archs):
    require(re.fullmatch(r"1[23]\.[0-9]+", cuda), "Expected CUDA 12.x or 13.x")
    return "1cu" + cuda.replace(".", "") + "".join("sm" + cc for cc in archs)


def offline_env(work, **settings):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("PIP_") and k != "PYTHONPATH"
    }
    return dict(
        env,
        TMPDIR=str(work),
        PIP_CONFIG_FILE=os.devnull,
        PIP_NO_INDEX="1",
        PIP_DISABLE_PIP_VERSION_CHECK="1",
        **settings,
    )


def build(source, work, output, archs):
    require(not output.exists(), f"Choose a new output directory, found {output}")
    compiler = shutil.which("nvcc")
    require(compiler, "Put the intended CUDA toolkit's bin directory first on PATH")
    nvcc = Path(compiler).resolve(strict=True)
    dump = nvcc.with_name("cuobjdump")
    require(dump.is_file(), f"Missing {dump}")
    version = subprocess.check_output([nvcc, "--version"], text=True)
    match = re.search(r"release (\d+\.\d+),", version)
    require(match, f"Unknown nvcc version: {version}")
    cuda = match.group(1)
    tag = build_tag(cuda, archs)
    codes = subprocess.check_output([nvcc, "--list-gpu-code"], text=True).split()
    for cc in archs:
        require("sm_" + cc in codes, f"{nvcc} cannot compile sm_{cc}")
    cmake = subprocess.check_output(["cmake", "--version"], text=True)
    version = re.match(r"cmake version (\d+)\.(\d+)", cmake)
    require(
        version and tuple(map(int, version.groups())) >= (3, 27),
        "CMake 3.27+ is required to bundle _frontiers.fatbin",
    )
    flags = shlex.join(
        [
            f"-DCMAKE_CUDA_COMPILER={nvcc}",
            f"-DCUDAToolkit_ROOT={nvcc.parent.parent}",
            "-DCMAKE_CUDA_ARCHITECTURES=" + ";".join(cc + "-real" for cc in archs),
            "-DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF",
        ]
    )
    env = offline_env(
        work, EASYGRAPH_ENABLE_GPU="ON", CUDA_VISIBLE_DEVICES="", CMAKE_ARGS=flags
    )
    env.setdefault("CMAKE_BUILD_PARALLEL_LEVEL", "1")
    py = [sys.executable, "-IB", "-m"]
    subprocess.run(
        [
            *py,
            "pip",
            "wheel",
            "-v",
            "--no-index",
            "--no-cache-dir",
            "--no-deps",
            "--no-build-isolation",
            "--wheel-dir",
            work,
            source,
        ],
        cwd=work,
        env=env,
        check=True,
    )
    (raw,) = work.glob("*.whl")
    subprocess.run(
        [*py, "wheel", "tags", "--build", tag, "--remove", raw],
        cwd=work,
        env=env,
        check=True,
    )
    (path,) = work.glob("*.whl")
    counts = check_wheel(path, tag, source, archs)
    with ZipFile(path) as wheel:
        for name, count in counts.items():
            file = wheel.extract(name, work)
            listing = subprocess.check_output(
                [dump, "--list-elf", file], text=True, cwd=work
            )
            images = re.findall(r"\.sm_([0-9]+[af]?)\.cubin\b", listing)
            require(
                sorted(images) == sorted(archs * count),
                f"Incomplete cuobjdump list for {name}",
            )
    receipt = dict(
        sdist_sha256=sha256(source),
        wheel=path.name,
        wheel_sha256=sha256(path),
        cuda=cuda,
        archs=archs,
        containers=counts,
        libc=platform.libc_ver(),
    )
    output.mkdir()
    shutil.move(path, output / path.name)
    (output / "build.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("Verified CUDA images", output / path.name, receipt["wheel_sha256"])
    print("build.json SHA-256", sha256(output / "build.json"))


def check_launchers(root, version):
    # pip generates these scripts outside site-packages. Never search the host PATH.
    scripts = Path(sys.prefix) / "bin"
    for path in (root / "_eggpu_console.py", scripts / "EGGPU", scripts / "mygpu"):
        if version == "1.6.3+eggpu.36":
            require(path.is_file(), f"Missing v56 launcher file {path}")
        elif version == "1.7.0":
            require(not os.path.lexists(path), f"Stale launcher file {path}")


def installed(path, runtime, device=None, archs=None):
    """Run in a new isolated interpreter after pip has finished replacing files."""
    from importlib.metadata import distribution

    import cpp_easygraph as cpp

    import easygraph as eg

    dist = distribution("Python-EasyGraph")
    root = Path(dist.locate_file("")).resolve()
    require(Path(sys.prefix).resolve() in root.parents, "Distribution outside venv")
    require(dist.version == path.name.split("-")[1], "Wrong installed version")
    check_launchers(root, dist.version)
    with ZipFile(path) as wheel:
        for module, name in (
            (cpp, Path(cpp.__file__).name),
            (eg, "easygraph/__init__.py"),
        ):
            require(
                name in wheel.namelist()
                and Path(module.__file__).resolve() == root / name,
                f"Wrong import {module}",
            )
        for name in wheel.namelist():
            if name.endswith("/") or ".dist-info/" in name:
                continue
            require(
                (root / name).read_bytes() == wheel.read(name), f"Stale file {name}"
            )
    native = runtime != "cpu"
    for attr in ("cpp_gpu_device_csr_cache_stats", "cpp_egmgpu_runtime_start"):
        require(
            callable(getattr(cpp, attr, None)) == native, f"Unexpected binding {attr}"
        )
    print("Installed", path.name, cpp.__file__)
    if native:
        print("CuPy", distribution(f"cupy-cuda{runtime}x").version)
    if device is None:
        return
    import cupy

    require(
        cupy.cuda.runtime.runtimeGetVersion() // 1000 == int(runtime),
        "CuPy CUDA runtime and native toolkit major differ",
    )
    devices = cpp.cpp_egmgpu_probe_topology()["devices"]
    matches = [d for d in devices if d["device_id"] == device]
    require(len(matches) == 1, f"Device {device} not visible")
    cc = matches[0]["compute_capability"].replace(".", "")
    require(cc in archs, f"Device {device} requires sm_{cc}, wheel contains {archs}")
    Path("device.json").write_text(json.dumps(matches[0]))
    print("Testing visible GPU", device, matches[0]["name"], "sm_" + cc)


def verify(
    source,
    work,
    output,
    previous,
    digest,
    build_sha256,
    device=None,
    report=None,
    wheelhouse=None,
):
    require(device is None or device >= 0, "Use a nonnegative visible GPU ordinal")
    require(report is None or not report.exists(), "Choose a fresh report path")
    previous = stage(previous, digest, work)
    same_version = check_previous(previous, source)
    record = json.loads(stage(output / "build.json", build_sha256, work).read_bytes())
    require(
        record["sdist_sha256"] == sha256(source), "Wheel built from different sdist"
    )
    archs = architectures(";".join(record["archs"]))
    cuda = record["cuda"]
    tag = build_tag(cuda, archs)
    (path,) = output.glob("*.whl")
    checks = work / "checks"
    require(record["wheel"] == path.name, "Wheel name differs from build.json")
    path = stage(path, record["wheel_sha256"], work)
    require(
        check_wheel(path, tag, source, archs) == record["containers"],
        "Wrong image counts",
    )
    major = cuda.split(".")[0]
    extra = f"[cuda{major}]"
    env = offline_env(work, MPLBACKEND="Agg")
    for name in (
        "EASYGRAPH_ENABLE_GPU",
        "EGGPU_ARENA_LIBRARY_DIR",
        "EGGPU_QUALIFY_ARENA_LIBRARY_DIR",
        "EGGPU_QUALIFY_NATIVE_DSO",
    ):
        env.pop(name, None)
    hidden = dict(env, CUDA_VISIBLE_DEVICES="")
    pip = [
        "-m",
        "pip",
        "install",
        "--no-index",
        "--no-cache-dir",
        "--only-binary=:all:",
    ]
    directories = wheelhouse or os.environ.get("PIP_FIND_LINKS", "").split()
    require(
        directories, "Supply local dependency wheels via --wheelhouse or PIP_FIND_LINKS"
    )
    for directory in directories:
        require(
            Path(directory).is_dir(), f"Expected a local wheel directory: {directory}"
        )
        pip.extend(["--find-links", Path(directory).resolve()])
    venv = work / "venv"
    subprocess.run(
        [sys.executable, "-IB", "-m", "venv", venv], cwd=work, env=hidden, check=True
    )
    py = venv / "bin/python"

    def run(*args, gpu=False):
        subprocess.run(
            [py, "-IB", *args], cwd=work, env=env if gpu else hidden, check=True
        )

    script = Path(__file__).resolve()
    run(*pip, "packaging", str(previous) + (extra if same_version else ""))
    run("-m", "pip", "check")
    run(script, "_installed", previous, "cpu")
    if same_version:
        run(checks / SMOKE)
        # A wheel build tag does not change the distribution version.
        run(*pip, "--force-reinstall", "--no-deps", path)
    else:
        run(*pip, "--upgrade", str(path) + extra)
    run("-m", "pip", "check")
    probe = [str(device), *archs] if device is not None else []
    run(script, "_installed", path, major, *probe, gpu=device is not None)
    run(checks / SMOKE)
    result = dict(
        build=record,
        build_sha256=build_sha256,
        from_wheel=previous.name,
        from_sha256=digest,
        device=None,
    )
    if device is not None:
        bundle = json.loads(
            subprocess.check_output(
                [
                    py,
                    "-IB",
                    checks / BUNDLED,
                    "--devices",
                    str(device),
                    "--require-bundle",
                ],
                cwd=work,
                env=env,
            )
        )
        require(
            bundle == dict(device=device, symbols=15, bundled=15, checks=90),
            f"Incomplete bundled path qualification: {bundle}",
        )
        result["bundled_paths"] = bundle
        run(checks / NATIVE, "--devices", str(device), gpu=True)
        platlib = subprocess.check_output(
            [py, "-IB", "-c", "import sysconfig; print(sysconfig.get_path('platlib'))"],
            text=True,
            cwd=work,
            env=hidden,
        ).strip()
        run(
            checks / JOURNAL,
            "--execute-gpu",
            "--device",
            str(device),
            "--expected-package",
            Path(platlib) / "easygraph",
            "--output",
            work / "arena.json",
            gpu=True,
        )
        result["device"] = json.loads((work / "device.json").read_text())
        result["arena"] = json.loads((work / "arena.json").read_text())
        require(
            result["arena"]["status"] == "PASS_GPU_SEMANTICS",
            "Arena qualification failed",
        )
    run("-m", "pip", "uninstall", "-y", "Python-EasyGraph")
    run(
        "-c",
        "from importlib.util import find_spec; "
        "assert not find_spec('easygraph') and not find_spec('cpp_easygraph')",
    )
    if report is not None:
        with report.open("x") as stream:
            json.dump(
                dict(result, upgrade="passed", uninstall="passed"), stream, indent=2
            )
    if device is None:
        print("Upgrade and removal verified. Hardware checks not run.")
    else:
        print(
            "Upgrade, bundled paths, native snapshot, Arena and removal checks passed"
            " on device",
            device,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("build", help="Build into a new directory")
    check = commands.add_parser(
        "verify-upgrade", help="Test replacement in a temporary venv"
    )
    for command in (create, check):
        command.add_argument("sdist", type=Path)
        command.add_argument("directory", type=Path)
        command.add_argument("--sha256", required=True, help="Trusted sdist SHA-256")
    create.add_argument("--archs", required=True, help="Requested SMs, e.g. '80;89'")
    check.add_argument("--from-wheel", type=Path, required=True)
    check.add_argument("--from-sha256", required=True, help="Trusted CPU wheel SHA-256")
    check.add_argument(
        "--build-sha256",
        required=True,
        help="Trusted build.json SHA-256 from the independent build log",
    )
    check.add_argument(
        "--wheelhouse",
        type=Path,
        action="append",
        help="Local dependencies (repeatable)",
    )
    check.add_argument(
        "--report", type=Path, help="Save the upgrade and optional GPU receipt"
    )
    check.add_argument(
        "--device", type=int, help="Also exercise this visible GPU ordinal"
    )
    args = parser.parse_args()
    require(
        sys.platform == "linux"
        and platform.libc_ver()[0] == "glibc"
        and platform.python_implementation() == "CPython"
        and (3, 10) <= sys.version_info[:2] <= (3, 15),
        "Use standard glibc Linux CPython 3.10 through 3.15",
    )
    directory = args.directory.resolve()
    with tempfile.TemporaryDirectory(dir=directory.parent) as tmp:
        work = Path(tmp)
        source = stage_source(args.sdist, args.sha256, work)
        if args.command == "build":
            build(source, work, directory, architectures(args.archs))
        else:
            verify(
                source,
                work,
                directory,
                args.from_wheel,
                args.from_sha256,
                args.build_sha256,
                args.device,
                args.report,
                args.wheelhouse,
            )


if __name__ == "__main__":
    if sys.argv[1:2] == ["_installed"]:
        installed(
            Path(sys.argv[2]),
            sys.argv[3],
            int(sys.argv[4]) if len(sys.argv) > 4 else None,
            sys.argv[5:],
        )
    else:
        try:
            main()
        except (
            ValueError,
            OSError,
            KeyError,
            BadZipFile,
            csv.Error,
            tarfile.TarError,
            subprocess.CalledProcessError,
        ) as error:
            raise SystemExit(str(error)) from None
