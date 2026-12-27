"""Offline file planning should not load the native executor."""

import json
import os
import subprocess
import sys

from pathlib import Path


def test_plan_offline_before_native_execution_imports(tmp_path):
    import easygraph

    snapshot = {
        "devices": [
            {
                "id": i,
                "name": "CUDA card",
                "capability": [8, 0],
                "supported": True,
                "total_bytes": 24 << 30,
                "free_bytes": 23 << 30,
                "sm_count": 108,
                "verified": True,
                "utilization": 0,
                "compute_processes": 0,
            }
            for i in range(2)
        ],
        "links": [],
        "cupy": True,
    }
    (tmp_path / "node.json").write_text(json.dumps(snapshot))
    (tmp_path / "g").write_text("01,1,2\n1,b,3\n01,b,7\n")
    script = """
import sys
import easygraph as eg

graph, labels = eg.gpu.from_edgelist("g", relabel="text")
assert labels == ("01", "1", "b")
source, target = labels.index("01"), labels.index("b")
batch = graph.weight_updates([source], [target], [2.5])
for backend in ("auto", "native"):
    for seq in ("w1", "q3"):
        plan = eg.gpu.run(
            graph, seq, source=source, backend=backend, output="array",
            updates=[batch] if seq == "q3" else None,
            dry_run=True, snapshot="node.json", count=2,
        )
        assert plan.offline and len(plan.steps) == 4
        assert all(set(step.devices) == {0, 1} for step in plan.steps)
        assert plan.cycles == (1 if seq == "q3" else 2)
        assert plan.updates_per_cycle == ((1,) if seq == "q3" else ())
        assert graph[source][target]["weight"] == 7
        assert eg.gpu.last_execution() is None
for module in ("_controller", "_native", "_bridge"):
    assert "easygraph.gpu."+module not in sys.modules, module

from easygraph.gpu import _controller, _native, _native_options, _native_run, _frozen_run
from easygraph.gpu import Session, PreparedInput
assert _native._rank_parameters is _native_options._rank_parameters
assert _controller.POLICIES is _native_options.POLICIES
assert _native_run.Session is Session and _frozen_run.PreparedInput is PreparedInput
assert _native._rank_parameters({"nstart":[2,1]},2)["nstart"].size==2
"""
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        PYTHONPATH=str(Path(easygraph.__file__).resolve().parent.parent),
    )
    subprocess.run(
        [sys.executable, "-B", "-c", script],
        env=env,
        cwd=tmp_path,
        check=True,
        timeout=90,
    )
