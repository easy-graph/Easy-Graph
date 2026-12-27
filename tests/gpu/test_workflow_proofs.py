"""Offline checks for the native verification scripts and guide examples."""

from types import SimpleNamespace

import pytest

from scripts.gpu import verify_guides
from scripts.gpu import verify_lifecycle


def test_traffic_requires_each_worker_even_on_a_cache_hit():
    delta = {0: {"weight_full_h2d_bytes": 2048}, 1: {"weight_full_h2d_bytes": 2048}}
    answer = SimpleNamespace(
        backend_metrics={
            "devices_used": (1, 0),
            "native_dynamic_patch": {"per_device_delta": delta},
        }
    )
    verify_lifecycle.require_bytes(verify_lifecycle.traffic(answer), full=2048)
    del delta[1]
    with pytest.raises(AssertionError):
        verify_lifecycle.traffic(answer)

    delta.update({0: {}, 1: {}})
    verify_lifecycle.require_bytes(verify_lifecycle.traffic(answer))
    delta.clear()
    with pytest.raises(AssertionError):
        verify_lifecycle.traffic(answer)


@pytest.mark.parametrize("name", ["placement.md", "state.md"])
def test_cpu_guide_examples_with_native_dependencies(name, tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.chdir(tmp_path)
    saved = b'{"devices":[]}'
    done, skipped = verify_guides.chapter(verify_guides.DOCS / name, False, saved)
    assert done and skipped
    if name == "placement.md":
        assert (tmp_path / "node.json").read_bytes() == saved
