"""Fast placement must not change GPU identity, eligibility, or measured paths."""

import sys

from types import SimpleNamespace

import pytest

from easygraph.gpu import _inventory
from easygraph.gpu import _link_probe
from easygraph.gpu import _tuning


@pytest.mark.parametrize(
    "peer,links,profiles,use_details",
    [
        (False, False, False, False),
        (False, True, False, True),
        (False, False, True, True),
        (True, False, False, True),
        (None, False, False, True),
    ],
)
def test_only_uncalibrated_non_peers_can_skip_link_detail(
    monkeypatch, peer, links, profiles, use_details
):
    calls = []
    nv = SimpleNamespace(
        NVMLError=OSError,
        nvmlDeviceGetCount=lambda: 8,
        nvmlSystemGetDriverVersion=lambda: "driver",
        nvmlDeviceGetHandleByIndex=lambda *a: pytest.fail("physical ID lookup"),
        nvmlDeviceGetTopologyCommonAncestor=lambda a, b: calls.append("links") or 50,
    )
    monkeypatch.setitem(sys.modules, "pynvml", nv)
    monkeypatch.setattr(_link_probe, "_has_samples", lambda: links)
    monkeypatch.setattr(_tuning, "_has_profiles", lambda: profiles)
    monkeypatch.setattr(_inventory, "_acquire", lambda x: None)
    monkeypatch.setattr(_inventory, "_handle", lambda nv, d: d.uuid)
    monkeypatch.setattr(_inventory, "_sample", lambda nv, h, d, s: calls.append(h) or d)
    monkeypatch.setattr(
        _inventory, "_host_affinity", lambda nv, h, d: calls.append("affinity") or d
    )
    cards = tuple(SimpleNamespace(uuid="uuid" + x, pci_bus=x) for x in ("7", "3"))
    peers = {(0, 1): peer}

    def sample():
        return _inventory._nvml(cards, peers, True)

    monkeypatch.setattr(_inventory, "mygpu", sample)
    sampled, paths, count, driver = _inventory._placement_inventory()
    assert sampled == cards and driver == "driver" and count == 8
    assert calls == ["uuid7", "uuid3"] + (["affinity", "links"] if use_details else [])
    assert paths[0].peer is peer
    assert paths[0].path == ("SYS" if use_details else "unknown")
    calls.clear()
    assert sample()[1][0].path == "SYS"
    assert calls == ["uuid7", "uuid3", "affinity", "links"]
