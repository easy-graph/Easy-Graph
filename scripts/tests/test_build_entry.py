"""Exercise local wheel entry points with a stand-in for python -m build."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest

from pathlib import Path


SCRIPTS = Path(__file__).resolve().parents[1]


class BuildEntryTests(unittest.TestCase):
    @unittest.skipIf((SCRIPTS.parent / "PKG-INFO").is_file(), "Checkout-only scripts")
    def test_rebuild_preserves_old_files_and_stops_before_packaging(self):
        if os.name == "nt":
            shell = ["cmd.exe", "/d", "/c"]
            entries = ["build_easygraph_windows.bat"]
        else:
            shell = ["bash"]
            entries = [
                "build_easygraph_linux.sh",
                "build_easygraph_macos.sh",
                "build_packages_linux.sh",
            ]
        for entry in entries:
            with self.subTest(entry=entry), tempfile.TemporaryDirectory() as tmp:
                caller = Path(tmp).resolve()
                root = caller / "source tree"
                scripts = root / "scripts"
                scripts.mkdir(parents=True)
                for name in entries:
                    shutil.copyfile(SCRIPTS / name, scripts / name)
                (caller / "build.py").write_text(
                    "import os, sys\nprint(os.getcwd(), *sys.argv[1:])\n"
                )
                env = dict(os.environ, PYTHONPATH=str(caller))
                env["PATH"] = os.path.dirname(sys.executable) + os.pathsep + env["PATH"]
                command = [*shell, str(scripts / entry)]
                options = dict(cwd=caller, env=env, text=True, capture_output=True)

                first = subprocess.run(command, **options)
                self.assertEqual(first.returncode, 0, first.stderr)
                self.assertEqual(first.stdout.strip(), f"{root} --wheel --no-isolation")

                old = root / "build/lib.old/easygraph/gpu/removed.py"
                old.parent.mkdir(parents=True)
                old.write_text("keep")
                retry = subprocess.run(command, **options)
                self.assertNotEqual(retry.returncode, 0)
                self.assertIn("build", retry.stderr)
                self.assertNotIn("--wheel", retry.stdout)
                self.assertEqual(old.read_text(), "keep")
