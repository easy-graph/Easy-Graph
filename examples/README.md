# EasyGraph examples

After [installing EasyGraph](../README.md#install), run these scripts from
the repository root. They include their own small graphs.

## Start on CPU or use CuPy

[eggpu_quickstart.py](eggpu_quickstart.py) shows `eg.gpu.info()` and runs
`G.run("w1", source="a")`. The direct edge reaches `c` in one hop, but the
cheapest path costs 3 via `b`. The example checks both rounds, including
PageRank and the isolated node, and prints the backend and devices for each step.
[eggpu_functions.py](eggpu_functions.py) checks individual `eg.*` calls
inside `eg.gpu.use()` using `eg.gpu.last_execution()`.

```bash
python examples/eggpu_quickstart.py
python examples/eggpu_functions.py
python examples/eggpu_quickstart.py --dry-run
```

The standard wheel works on CPU (`default` with no devices). Automatic
selection can use CUDA (`cooperative`) with Python 3.10+, a compatible
NVIDIA driver and the [cuda12 or cuda13 extra](../README.md#use-a-specific-gpu).
`--dry-run` only previews placement. Reused bytes count graph inputs.

On a CUDA machine, choose one of these commands. The example fails if
any step misses the requested devices or count.

```bash
python examples/eggpu_quickstart.py --devices 0
python examples/eggpu_quickstart.py --devices 0 1
python examples/eggpu_quickstart.py --count 2
```

## Revisit a native snapshot

[eggpu_continuous.py](eggpu_continuous.py) requires a separate
[Linux CUDA build for native sessions](../docs/gpu/README.md#native-sessions).
Installing a CuPy extra alone does not provide this runtime.

```bash
python examples/eggpu_continuous.py --devices 0
python examples/eggpu_continuous.py --devices 0,1
```

The script checks the devices and distances on the original path, raises
the first edge cost from 1 to 3, checks the new distances and BFS levels,
then revisits the original snapshot. Add `--budget-mib 64` for a 64 MiB
[retained-state budget](../docs/gpu/state.md) per GPU.

By default the script removes its temporary partitions on exit, even if
the session fails to open. To keep files, pass `--directory` with a fresh
path. The script refuses to overwrite `G0`, `topology` or `versions/G1`.
Use a new path for each run when keeping files.
