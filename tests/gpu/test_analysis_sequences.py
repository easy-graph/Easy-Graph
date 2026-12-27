"""Multi-graph file workflows preserve vertex identities and input versions."""

import gzip
import json

from dataclasses import replace

import numpy as np
import pytest

import easygraph as eg


@pytest.fixture
def tables(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.chdir(tmp_path)
    data = {
        "g.csv": 'source,target,weight\n001,"门,东",5\n"门,东",乙,1\n001,乙,8\n乙,3,0\n',
        "h.csv.gz": "source,target,weight\n甲,乙,1\n乙,3,5\n",
        "k.csv": "001,甲,1\n",
    }
    files = {}
    for name, content in data.items():
        path = tmp_path / name
        if name.endswith(".gz"):
            with gzip.open(path, "wt", encoding="utf-8-sig") as out:
                out.write(content)
        else:
            path.write_text(content, encoding="utf8")
        files[path] = path.read_bytes()
    graphs, labels = zip(*(eg.gpu.from_edgelist(p, relabel="text") for p in files))
    sources = tuple(ids.index(key) for ids, key in zip(labels, ("001", "甲", "001")))
    pos = labels[0].index
    updates = [
        [(pos("001"), pos("门,东"), 1.25), (pos("门,东"), pos("乙"), 3)],
        [(pos("001"), pos("乙"), 2), (pos("乙"), pos("3"), 7)],
    ]
    yield graphs, labels, sources, updates
    assert all(p.read_bytes() == original for p, original in files.items())


@pytest.fixture
def snapshot(tmp_path):
    d = eg.gpu.Device(
        2,
        "Example",
        "a",
        "",
        (8, 0),
        108,
        40 << 30,
        free_bytes=39 << 30,
        supported=True,
        utilization=0,
        compute_processes=0,
        memory_mhz=1215,
        memory_bus_bits=5120,
        clock_mhz=1410,
    )
    inv = eg.gpu.Inventory(
        (d, replace(d, id=7, uuid="b")),
        (eg.gpu.Link(2, 7, False, "SYS"),),
        2,
        "fixture",
        "test",
        True,
    )
    path = tmp_path / "snapshot.json"
    path.write_text(json.dumps(inv.to_dict()), encoding="utf8")
    return path


def test_q3_maps_original_ids_and_checks_versions(tables, snapshot):
    graphs, labels, sources, batches = tables
    assert labels[0] == ("001", "3", "乙", "门,东")
    graph = graphs[0]
    updates = [[], *batches]
    plan = graph.run(
        "q3", source=sources[0], updates=updates, dry_run=True, snapshot=snapshot
    )
    assert plan.cycles == 3 and plan.updates_per_cycle == (0, 2, 2)
    steps = graph.run("q3", source=sources[0], updates=updates).steps
    assert [s.operation for s in steps] == ["bfs", "sssp", "wcc", "pr"] * 3
    for cycle, (a, b, c, d) in enumerate(
        ((5, 8, 1, 0), (1.25, 8, 3, 0), (1.25, 2, 3, 7))
    ):
        block = steps[4 * cycle : 4 * cycle + 4]
        assert all(s.cycle == s.generation == cycle for s in block)
        bfs, sssp, wcc, pr = (s.value for s in block)
        distance = min(b, a + c)
        np.testing.assert_array_equal(bfs, [0, 2, 1, 1])
        np.testing.assert_array_equal(sssp, [[0, distance + d, distance, a]])
        np.testing.assert_array_equal(wcc, [0, 0, 0, 0])
        transition = np.zeros((4, 4))
        transition[0, [2, 3]] = [b / (a + b), a / (a + b)]
        transition[3, 2] = 1
        transition[1, :] = 0.25
        if d:
            transition[2, 1] = 1
        else:
            transition[2, :] = 0.25
        expected = np.linalg.solve(
            np.eye(4) - 0.85 * transition.T, np.full(4, 0.15 / 4)
        )
        np.testing.assert_allclose(pr, expected, atol=1e-6, rtol=0)


def test_w2_does_not_mix_two_graphs(tables):
    graphs, labels, sources, updates = tables
    run = eg.gpu.run(
        graphs[:2], "w2", graph_sources=sources[:2], updates=updates, output="array"
    )
    assert [s.graph_index for s in run.steps] == [0, 0, 1, 0] * 2
    assert [s.operation for s in run.steps] == ["bfs", "sssp", "bfs", "sssp"] * 2
    assert labels[0].index("3") != labels[1].index("3")
    for cycle, costs in enumerate(([0, 4.25, 4.25, 1.25], [0, 9, 2, 1.25])):
        first, before, other, after = run.steps[4 * cycle : 4 * cycle + 4]
        np.testing.assert_array_equal(first.value, [0, 2, 1, 1])
        np.testing.assert_array_equal(other.value, [2, 1, 0])
        np.testing.assert_array_equal(before.value, [costs])
        np.testing.assert_array_equal(after.value, [costs])


def test_w3_three_label_spaces_and_repeated_steps(tables):
    graphs, labels, sources, _ = tables
    assert labels == (("001", "3", "乙", "门,东"), ("3", "乙", "甲"), ("001", "甲"))
    run = eg.gpu.run(graphs, "w3", graph_sources=sources, output="array")
    expected = ([0, 2, 1, 1], [[0, 6, 6, 5]], [2, 1, 0], [[6, 1, 0]], [0, 1], [[0, 1]])
    assert len(run.steps) == 24
    for i, step in enumerate(run.steps):
        assert step.graph_index == (i // 2) % 3
        assert step.operation == ("bfs", "sssp")[i % 2]
        np.testing.assert_array_equal(step.value, expected[i % 6])


@pytest.mark.parametrize("backend", ["native", "auto"])
@pytest.mark.parametrize("preset", ["q3", "w2", "w3"])
def test_fixed_group_plans_preserve_order(
    tables, snapshot, preset, backend, monkeypatch
):
    from easygraph.gpu import _cooperative

    def forbidden(*a, **kw):
        pytest.fail("offline placement requested live devices")

    monkeypatch.setattr(_cooperative, "mygpu", forbidden)
    graphs, _, sources, updates = tables
    n = {"q3": 1, "w2": 2, "w3": 3}[preset]
    options = dict(
        backend=backend,
        graph_sources=sources[:n],
        snapshot=snapshot,
        dry_run=True,
        output="array",
    )
    if preset != "w3":
        options["updates"] = updates
    if backend == "native":
        options["partition"] = "work"
        if preset == "q3":
            options["rank_start"] = "previous"
    for placement in (dict(count=2), dict(devices=(7, 2))):
        plan = eg.gpu.run(graphs[:n], preset, **options, **placement)
        assert plan.offline and plan.cycles == 2
        assert {s.graph_index for s in plan.steps} == set(range(n))
        for step in plan.steps:
            assert set(step.devices) == {2, 7}
            if "devices" in placement:
                assert step.devices == (7, 2)


def test_large_signed_ids_and_mirrored_edits(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    a, b, c = -(2**63), 2**53 + 1, 2**63 - 1
    path = tmp_path / "edges"
    path.write_text(f"{a} {b} 2\n{b} {c} 6\n")
    graph, ids = eg.gpu.from_edgelist(path, directed=False, relabel=True)
    assert ids.tolist() == [a, b, c]
    pos = ids.tolist().index
    edits = [(pos(b), pos(a), 1), (pos(a), pos(b), 4), (pos(c), pos(b), 2.5)]
    out = graph.run("q3", source=pos(c), updates=[edits])
    np.testing.assert_array_equal(out.last("sssp"), [[6.5, 2.5, 0]])
    np.testing.assert_array_equal(
        graph.run("sssp", source=pos(a)).last("sssp"), [[0, 4, 6.5]]
    )


@pytest.mark.parametrize(
    "n,preset,options",
    [
        (1, "q3", {}),
        (1, "w2", dict(updates=[[]])),
        (2, "w3", {}),
        (1, "w1", dict(updates=[[]])),
        (1, "q3", dict(updates=[[]], cycles=2)),
        (2, "w2", dict(updates=[[], []], graph_sources=[0])),
        (1, "q3", dict(updates=[[]], rank_start="resident")),
        (1, "w1", dict(partition="work")),
    ],
)
def test_bad_requests_fail_before_work(tables, n, preset, options):
    graphs, _, _, _ = tables
    with pytest.raises(ValueError):
        eg.gpu.run(graphs[:n], preset, source=0, **options)


@pytest.mark.parametrize("bad", [(0, 1, 2), (2, 0, 1), (4, 2, 2), (0, 2), (0, 2, -1)])
def test_bad_later_batch_leaves_first_version_intact(tables, bad):
    graphs, _, sources, updates = tables
    graph = graphs[0]
    with pytest.raises(ValueError):
        graph.run("q3", source=sources[0], updates=[updates[0], [bad]])
    result = graph.run("sssp", source=sources[0])
    assert result.steps[0].generation == 0
    np.testing.assert_array_equal(result.last("sssp"), [[0, 6, 6, 5]])
