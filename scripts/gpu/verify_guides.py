"""Run the Python examples in this checkout against the installed package.

Use an editable checkout or install its wheel first. The full --cuda run
uses two allocated, idle GPUs. CPU mode accepts a saved GPU inventory.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs/gpu"

# These blocks exercise native state, explicit CUDA placement or measurements.
# Their dependents (e.g. reading a tuning file) also need CUDA.
HARDWARE = (
    "eg.gpu.tune",
    "eg.gpu.load_tuning",
    "Session.native",
    'backend="native"',
    'run.cache.get("staged_payload_bytes")',  # Reads the native Q3 run in state.md.
    "eg.gpu.benchmark_links",
    "eg.gpu.prepare(",
    "eg.gpu.use(count=",
    "eg.gpu.use(devices=",
)


def stops(archive):
    table = 'source,target,weight\n001,1,2\n1,"上海,站",1.5\n001,"上海,站",7\n'
    Path("stops.csv").write_text(table, encoding="utf-8")
    if archive:
        import easygraph as eg

        graph, ids = eg.gpu.from_edgelist("stops.csv", relabel="text")
        graph.save_npz("stops-graph.npz", ids=ids)


def manifest():
    import numpy as np

    np.array([0, 2, 3, 3, 3], dtype="i4").tofile("offsets")
    np.array([1, 2, 2], dtype="i4").tofile("indices")
    np.array([2, 8, 1], dtype="f8").tofile("weights")
    meta = {
        "format": "eggpu-csr-v1",
        "node_labels": "zero_based_contiguous",
        "num_nodes": 4,
        "num_entries": 3,
        "directed": True,
        "offsets_path": "offsets",
        "offset_dtype": "int32",
        "indices_path": "indices",
        "index_dtype": "int32",
        "weights_path": "weights",
        "weight_dtype": "float64",
        "weight_key": "weight",
    }
    Path("graph.json").write_text(json.dumps(meta))


def chapter(path, cuda, snapshot):
    text = path.read_text(encoding="utf-8")
    if path == ROOT / "README.md":
        text = text.split("## GPU graph processing", 1)[-1]
    # placement.md creates its own inventory before the offline examples.
    save_node = 'open("node.json", "x"'
    if "node.json" in text and save_node not in text:
        if snapshot is None:
            import easygraph as eg

            snapshot = json.dumps(eg.gpu.info().to_dict(), allow_nan=False).encode()
        Path("node.json").write_bytes(snapshot)
    if 'read_eggpu_csr("graph.json")' in text:
        manifest()

    env = {}
    stops_ready = False
    done = skipped = 0
    for match in re.finditer(
        r"^\x60{3}python\n([\s\S]*?)^\x60{3}\s*$", text, re.MULTILINE
    ):
        snippet = match.group(1)
        start = text.count("\n", 0, match.start()) + 1
        key = f"{path.relative_to(ROOT)} line {start + 1}"
        program = compile(snippet, key, "exec")
        if not cuda and any(term in snippet for term in HARDWARE):
            print("Requires CUDA", key)
            skipped += 1
            continue
        # CSV examples write their own archive. Only standalone archive
        # examples need one supplied before the first read.
        if not stops_ready and ("stops.csv" in snippet or "stops-graph.npz" in snippet):
            stops(archive="stops.csv" not in snippet)
            stops_ready = True
        print("Checking", key, flush=True)
        exec(program, env)  # noqa: S102 - fixed guides from this checkout only
        if save_node in snippet and snapshot is not None:
            Path("node.json").write_bytes(snapshot)
        done += 1

    if not done:
        raise RuntimeError(f"No examples checked in {path}")
    if cuda and path.stem in ("placement", "zh-CN") and "rank.json" in text:
        assert Path("rank.json").stat().st_size
    return done, skipped


def check_examples(cuda, snapshot):
    if snapshot is not None:
        import easygraph as eg

        node = eg.gpu.read_snapshot(snapshot)
        plan = eg.gpu.run(eg.path_graph(4), "w1", source=0, dry_run=True, snapshot=node)
        assert plan.offline and set(plan.devices) <= set(node.available)
        assert [s.operation for s in plan.steps] == ["pr", "wcc", "bfs", "sssp"]

    python = [sys.executable]
    if sys.flags.isolated:
        python.append("-I")
    examples = ROOT / "examples"
    with tempfile.TemporaryDirectory() as cwd:
        devices = ["--devices", "0", "1"] if cuda else []
        subprocess.run(
            [*python, examples / "eggpu_quickstart.py", *devices], check=True, cwd=cwd
        )
        subprocess.run([*python, examples / "eggpu_functions.py"], check=True, cwd=cwd)
        if cuda:
            subprocess.run(
                [*python, examples / "eggpu_continuous.py", "--devices", "0,1"],
                check=True,
                cwd=cwd,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--cuda", action="store_true", help="Include the two-GPU examples"
    )
    mode.add_argument("--snapshot", type=Path, help="JSON from eg.gpu.info().to_dict()")
    parser.add_argument("--language", choices=["en", "zh", "both"], default="both")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O so the examples can check their answers")
    if not args.cuda:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if not DOCS.is_dir():
        return check_examples(args.cuda, args.snapshot)
    snapshot = args.snapshot.read_bytes() if args.snapshot else None
    chapters = []
    if args.language != "zh":
        chapters = [ROOT / "README.md", DOCS / "placement.md", DOCS / "state.md"]
        if (DOCS / "README.md").exists():
            chapters.append(DOCS / "README.md")
    if args.language != "en":
        chapters.append(DOCS / "zh-CN.md")
    checked = skipped = 0
    for path in chapters:
        before = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                done, skip = chapter(path, args.cuda, snapshot)
                checked += done
                skipped += skip
            finally:
                os.chdir(before)
    print(f"Documentation examples executed {checked}, skipped {skipped}")


if __name__ == "__main__":
    main()
