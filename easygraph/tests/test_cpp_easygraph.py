import pytest

import easygraph as eg

from easygraph.tests import require_cpp
from easygraph.tests import script_test_cpp_easygraph


@pytest.mark.parametrize("name", ["Graph", "DiGraph"])
def test_cpp_easygraph(name, tmp_path, monkeypatch):
    require_cpp()
    monkeypatch.chdir(tmp_path)
    existing = tmp_path / "test.txt"
    existing.write_bytes(b"keep this file")

    tester = script_test_cpp_easygraph.Tester(
        getattr(eg, name), getattr(eg, name + "C")
    )
    tester.test()
    assert existing.read_bytes() == b"keep this file"
