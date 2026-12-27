# How to verify the EasyGraph 1.7 GPU implementation

Start with the [workflow and version examples](state.md). For installed
package checks, set `scripts="$PWD/scripts/gpu"` at the checkout root,
then run the scripts from outside the tree. The host checks work without
GPUs. Native CUDA sessions require the Linux CUDA build. Installing CuPy
alongside the default CPU wheel enables the CuPy path only.

Limit visibility to your allocation before starting Python. For example,
`CUDA_VISIBLE_DEVICES=3,5` maps those devices to logical IDs 0 and 1.
Run two-device checks only when both devices are available.

## Choose the interface for the question

| What you want to check | Public interface | Scope of the result |
| --- | --- | --- |
| Graph analysis in existing programs | Ordinary EasyGraph calls inside `eg.gpu.use()`, or `eg.gpu.run` | 16 functions. Check each step's actual backend and logical devices. |
| One GPU group for a sequence | `eg.gpu.run(G, "w1", source=0, backend="native")` for `G = eg.path_graph(4)` | PageRank, WCC, BFS and SSSP. The call closes its session on return. |
| Versioning, live readers and bytes reclaimed per GPU | `eg.gpu.Session.native` | The four core functions plus weighted PageRank. Input versions can outlive individual queries. |
| Graphs that never change | `eg.gpu.Session.native_static` | Pre-partitioned inputs. Use a versioned session for update experiments. |

W1 requires a source in the graph, including for `dry_run=True`. For
a graph labeled `"A"`, `"B"`, `"C"`, use `source="A"`. A missing or
unknown source raises `ValueError` before the first step.

Use `eg.gpu.operators()` for the function list and `eg.gpu.info()` for
device and link information. To run a small CuPy kernel on eligible idle
devices, use a separate process before the two-device checks.

```python
import easygraph as eg

info = eg.gpu.info(check=True)
print(info.message, info.verified_count)
for card in info.devices:
    print(card.id, card.verified, card.reason, card.idle_reason)
passed = {card.id for card in info.devices if card.verified is True}
print("Both requested GPUs verified", {0, 1}.issubset(passed))
```

Count only `verified is True` (JSON `true`) on each intended ID.
`None` means untested, including incompatible devices, busy devices
and those with unknown load. `False` means the probe ran into an error.
Read `reason` and `idle_reason` for each device. A normal exit is possible
even if all checks were skipped. A count of zero or one cannot confirm a
pair. Two individual passes still leave peer transfers and native execution
to be checked.

For each timed calculation, record the actual `backend` and `devices` from
`run.steps` or inspect `eg.gpu.last_execution()` after an ordinary call.
Exclude CPU fallback from GPU results. The cooperative executor reports
its [device view cache](../../easygraph/gpu/_retained_views.py) through
`eg.gpu.cache_info()`. Measure allocation-level D-Maintain and A-Retain
with the native session below.

For a one-pass pair, use the 1.7 verifier that reads counters from
`run.steps`. Run the file API in a fresh Python process. Check
both device orders, both file formats, asymmetric traffic, zero traffic
and the crossover to dense messages. `--tiled` adds graphs with more than
four million vertices. Each row of JSON records the number of distinct
senders, expected slots, transfer route, score bytes, sweeps and L1
distance from an independent NumPy iteration. An unplanned solver change
fails the check. On a peer-capable allocation, add `--require-peer` to
also reject a host-staged score transfer. A direct copy counts once.
A staged copy counts the two completed legs and any speculative download.
With `--mixed`, each device order also produces four records. They check
a repeated PR → WCC → BFS → SSSP sequence, a dense component exchange
and PageRank convergence with automatic transport and FP64. Compare
values, residuals and per-step byte counts. A complete run of the
following command produces 36 JSON records.

```bash
python "$scripts/verify_paired_snapshot.py" --devices 0 1 --tiled --mixed
```

## From a request to a returned result

| Paper item | Implementation | Evidence to inspect |
| --- | --- | --- |
| §II, §V.A — graph and request identity | [Workflow compilation](../../easygraph/gpu/_pipeline.py), [prepared CSR](../../easygraph/gpu/_memory.py), [native workflow](../../easygraph/gpu/_native_run.py) | Public node order, exact source IDs, layout and partition signatures, topology-only views, changed versions. |
| §III, Eqs. 4–7, Algorithm 1 — D-Maintain | [Version registry](../../easygraph/gpu/_dynamic.py), [committed partitions](../../cpp_easygraph/runtime/egmgpu_partition_loader.cpp), [device state](../../gpu_easygraph/runtime/partitioned_device_state.cpp) | Compatible components are shared. A sparse aligned weight update uses exclusive patching or device copy-on-write. Missing, incompatible and dense changes require preparation. A reader still sees its original values. |
| §IV, Eqs. 8–13 — physical allocations | [Device inventory](../../gpu_easygraph/runtime/managed_state_inventory.h), [release receipts](../../easygraph/gpu/_receipts.py) | Count each allocation once. Keep leased holders and their dependencies. Removing only one of several holders may release zero shared bytes. |
| §IV, Eqs. 14–17, Algorithm 2 — A-Retain | [Candidate selection](../../easygraph/gpu/_controller.py) | Use `policy="closure"`. Check grouped candidates and prefix unions, the 32-request history, deduplicated signatures, actual released bytes and the final deficit. An infeasible budget raises an error. |
| §V.B, Table III — algorithm coverage | [Public registry](../../easygraph/_gpu_operators.py), [operator contracts](../../easygraph/gpu/_operations.py) | Verify every function on its supported graph type. Explicitly request a device set to expose fallback. |
| §V.C — result ownership and revisits | [Host assembly](../../cpp_easygraph/runtime/egmgpu_owned_rows.h), [lease handling](../../easygraph/gpu/_snapshot_lease.py), [history](../../easygraph/gpu/_controller.py) | Retained arrays survive eviction and close. `policy="closure_refault"` enables the optional revisit multiplier within 32 requests. |
| §VI, Eq. 18 — retention budget | [Budget calculation](../../easygraph/gpu/_budgets.py) | Per device, keep the largest input plus the chosen fraction of the remaining input bytes. Include workspaces in retained usage. Driver allocations and active peaks can exceed this retained-state budget. |

## Check edge tables and returned arrays

Run the following from this checkout against an installed build.

```sh
python -m pytest -q -rs tests/gpu/test_numeric_edgelist.py tests/gpu/test_dense_paths.py
python -m pytest -q -rs tests/gpu/test_compact_host_workflow.py
```

The compact CPU checks exercise both PageRank orientations, all-zero
and extreme strengths, disconnected inputs, weight edits, serialization
and the sparse fallback. They also check the smallest vertex in each
strong component, shared compact rows, and a 100,000-edge directed chain.
They require a compiled CPU or CUDA extension
and report skips if it is missing. They do not establish CUDA performance.

The table tests cover compressed files, sparse labels,
input ownership, repeated undirected edges and zero costs. With CUDA,
they verify every BFS hop, shortest distance and component in a directed
tree and check which devices ran the sequence. Count skipped device cases
separately. The dense tests also check lifetime of the returned arrays.

### Check one large shortest path queue

On an allocated GPU with the cooperative extension, run
`python "$scripts/verify_queue_spill.py" --device 0 --boundaries`.
Allow about 0.7 GiB of host and device storage each, plus the CUDA context.
The source reaches every other vertex at distance two. Rows longer than
64 edges contribute multiple tiles. A single distance bucket needs more
queue entries than vertices. The test checks the allocation size, switches
to a source with only a self-loop and repeats the original query after
overwriting its previous output.

For eligible single-device snapshots with positive integer costs up to 16,
at least 134,217,728 adjacency entries and 8 to 32 entries per vertex on
average, the local kernel can borrow the destination until the final write.
The overflow queue has at most `n + floor(m / 64)` 32-bit entries. The
destination has room for `2n`. The grid synchronizes before distances
overwrite that queue. The bitmap and distributed variants keep their own
layouts. The boundary cases vary the edge count on both sides of the
dispatch thresholds.

## Run the checks

With the matching wheel installed, run the CPU suite in a fresh checkout
with CUDA hidden. The EasyGraph configuration also collects the native
community tests (named `cpp_*_test.py`) and the packaging tests. The
standalone suite lives under `tests/`. The optional test dependencies
below cover GraphML, Graphviz, tensors, and the reference calculations.
For a quick classroom check, select only the label tests.

```sh
python -m pip install pytest networkx pandas torch lxml pygraphviz
CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg python -m pytest -q -rs
CUDA_VISIBLE_DEVICES="" python -m pytest -q -rs tests/gpu/test_query_labels.py
```

Read the skip reasons. A CPU pass cannot establish that a CUDA kernel
ran. Use a separate process on the intended hardware for the GPU checks.

### Check the guide examples

Use the matching extension, pandas and NetworkX. The verifier executes
Python blocks in reading order in a temporary directory per guide.
Run `python "$scripts/verify_guides.py"` for both guides with CUDA hidden.
Use `--language en` or `--language zh` to select one.

For offline planning, save a device inventory in a fresh file on the
target host. The ordinary inspection call keeps its result in memory.

```python
import json
import easygraph as eg

with open("node.json", "x", encoding="utf-8") as out:
    json.dump(eg.gpu.info().to_dict(), out, allow_nan=False)
```

On the CPU host, place `node.json` in the working directory for this check.

```sh
python "$scripts/verify_guides.py" --language zh --snapshot node.json
```

Report the executed and skipped counts separately. A snapshot only tests
planning. To include explicit placement, single-operation calibration and
native sessions, use a fresh process on two allocated idle GPUs with the
Linux CUDA build and CuPy. The two modes are mutually exclusive.

```sh
python "$scripts/verify_guides.py" --language zh --cuda
```

### Check operators and state

The operator check uses NetworkX and SciPy as development dependencies.
It compares centrality, components, distances and spanning forests to
independent algorithms. It computes structural-hole scores from the
mutual-strength matrix. The inputs include nonconsecutive labels, an
isolate, a weight change and a topology change. A GPU run rejects a
silent CPU fallback.

```sh
python "$scripts/verify_operators.py" --counts 0
python "$scripts/verify_operators.py" --counts 1 2 --cases 12
python "$scripts/verify_operators.py" --counts 1 2 --cases 4 --retention closure_refault --per-device-bytes 4096
python "$scripts/verify_workflows.py" --counts 1 2
python "$scripts/verify_workflows.py" --counts 1 2 --planned
python "$scripts/verify_preload.py" --devices 0
python "$scripts/verify_preload.py" --devices 0 --cupy
python "$scripts/verify_preload.py" --devices 1 0 --cupy
python "$scripts/verify_output_budget.py" --devices 0 --large
python "$scripts/verify_output_budget.py" --devices 1 0 --large
python "$scripts/verify_csr_preload.py" --devices 0
python "$scripts/verify_csr_preload.py" --devices 1 0
python "$scripts/verify_workflows.py" --counts 1 2 --partition work
python "$scripts/verify_lifecycle.py" --counts 1 2 --memory
python "$scripts/verify_lifecycle.py" --counts 1 2
python "$scripts/verify_version_storage.py" --counts 1 2
# Fresh Python process, matching cooperative CUDA build on each selected device.
python "$scripts/verify_compact_workflow.py" --devices 0 1
python "$scripts/verify_device_snapshot.py" --devices 0 1 --automatic
python "$scripts/verify_device_frontiers.py" --devices 0 1
compute-sanitizer --tool memcheck --error-exitcode 91 \
  python "$scripts/verify_device_frontiers.py" --devices 0
# CPU only, with the optional compiled extension. No Numba import.
python "$scripts/verify_arena_coo.py" --nodes 250000 --repeats 6
python "$scripts/verify_resident_wcc.py" --check-inputs
python "$scripts/verify_resident_wcc.py" --device 0
python "$scripts/verify_owned_results.py" --check-inputs
python "$scripts/verify_owned_results.py" --counts 1 2
python "$scripts/verify_weighted_pagerank.py" --counts 1 2
python "$scripts/verify_reclamation.py" --counts 1 2
```

The resident WCC check requires cooperative launch. It checks both sides
of the vertex and arc thresholds against SciPy, including loops, isolates,
skewed rows and a bridge beyond the first two arcs. It checks host arrays,
device arrays, Python components, weight edits and topology invalidation.
Run the same command under `compute-sanitizer --tool memcheck` to check
the CUDA memory accesses.

The ownership check keeps every return value alive until after session
close and checks the five native requests against a weighted star and
an isolated vertex. On a Linux host with `MADV_POPULATE_WRITE`, two host
threads and default assembly, use `--require-lookahead` to verify that
page preparation starts on the large input and stays off on the small one.

The version check compares every SSSP distance with independent SciPy
Dijkstra results and validates weighted PageRank by its fixed-point
residual. It revisits both the root and a different branch after updates.
It includes dense and sparse host columns and a full device upload control.

Test host BFS and WCC partition plans from the checkout root without a
GPU. The program models both directions of the label exchange and checks
the resulting labels against a host reference. It also checks that input
arrays stay shared. Actual CUDA execution is covered separately above and
in `verify_forest.py`. Run `python scripts/gpu/verify_forest.py --check-inputs`
to build all eight cases and check their component labels with SciPy on
the CPU before allocating a GPU. Run the following tests on an idle
allocation to compare the transpose engines and both directions of the
shortest-path exchange. The weighted transpose test uses about 388 MiB
for the input and output sparse arrays, plus cuSPARSE workspace and
the query state.

```sh
python "$scripts/verify_transpose.py" --device 0
python "$scripts/verify_transpose.py" --device 0 --weighted
python "$scripts/verify_ordered_rank.py" --devices 0
python "$scripts/verify_row_updates.py" --devices 0
python "$scripts/verify_sssp_routes.py"
python "$scripts/verify_sssp_routes.py" --reverse
```

Run the two-device cases only when both devices are available. Inspect
preparation decisions at the single-device workspace boundary, compare
both host builders and check cached plans in both session types.

```sh
python "$scripts/verify_transpose.py" --device 1 --peer 0
python "$scripts/verify_transpose.py" --device 0 --peer 1 --static
python "$scripts/verify_transpose.py" --device 1 --peer 0 --static --weighted
python "$scripts/verify_ordered_rank.py" --devices 1 0
python "$scripts/verify_row_updates.py" --devices 1 0
```

The repeatability test exercises split rows, vector widths 8, 16 and
32, and both native schedules. It compares three solves of each case
against each other and against the independent PageRank equation. The
row test checks repeated changes, a new dangling row, a fractional edit,
a restore and one weight above 255, and a sibling version.

The following extra check needs just one allocated device. It compares
1 to 8 logical partitions with the host reference using unit weights
and FP64 weights. It measures correctness of the merge independently of
the physical interconnect.

```sh
out=$(mktemp -d)
nvcc -O3 -std=c++17 -arch=native -I gpu_easygraph/runtime \
  scripts/gpu/verify_range_partitions.cu \
  gpu_easygraph/runtime/pagerank_cusparse_transpose.cpp \
  gpu_easygraph/runtime/partitioned_pagerank_reference.cpp \
  -lcusparse -o "$out/partitions"
compute-sanitizer --tool memcheck --error-exitcode 1 "$out/partitions" 0
```

Run this CPU-only block from the checkout root. Exit 77 from `csr-order`
means the vector path was skipped. Other failures stop the block and
return a nonzero status even after temporary files are removed.

```sh
(
    set -eu
    out=$(mktemp -d)
    trap 'rm -f "$out/csr-order" "$out/plans" "$out/weights" "$out/labels" "$out/results" && rmdir "$out"' EXIT
    c++ -std=c++17 -O2 scripts/gpu/verify_csr_order.cpp -o "$out/csr-order"
    "$out/csr-order" || {
        rc=$?
        [ "$rc" -eq 77 ] || exit "$rc"
        echo "SKIP: CSR order check requires NEON or AVX2"
    }
    c++ -std=c++17 -O2 -I gpu_easygraph/runtime \
        scripts/gpu/verify_host_plans.cpp \
        gpu_easygraph/runtime/partitioned_bfs_plan.cpp \
        gpu_easygraph/runtime/partitioned_wcc_plan.cpp -o "$out/plans"
    "$out/plans"
    c++ -std=c++11 -O2 -pthread -I gpu_easygraph/runtime \
        scripts/gpu/verify_weight_scan.cpp \
        gpu_easygraph/runtime/partitioned_sssp_plan.cpp -o "$out/weights"
    for mode in scalar parallel auto
    do
        EGGPU_SSSP_HOST_SCAN="$mode" "$out/weights"
    done
    c++ -std=c++11 -O2 -I cpp_easygraph/runtime \
        scripts/gpu/verify_wcc_certificate.cpp -o "$out/labels"
    "$out/labels"
    c++ -std=c++11 -O2 -pthread -I cpp_easygraph/runtime \
        scripts/gpu/verify_output_conversion.cpp -o "$out/results"
    for mode in portable convert auto
    do
        EGGPU_HOST_RESULT="$mode" "$out/results"
    done
)
```

See the [kernel and communication checks](state.md#check-the-implementation)
for long paths, weighted ties, forests and asymmetric PageRank halos.
To measure transfers explicitly on an allocated idle pair, use
`eg.gpu.benchmark_links(devices=(0, 1))`. Check its `message` and the
pair's `transfer_gbs` in `links`. A topology label alone does not
establish working peer access or measured bandwidth.

### Verify storage, transfers and owned outputs together

Use a CUDA build for the Python checks. Start each command in a fresh
process so a retained view from one case cannot influence the next case.

```sh
python "$scripts/verify_projection_windows.py" --devices 0 --require-bundle
python "$scripts/verify_projection_windows.py" --devices 1,0 --require-bundle
python "$scripts/verify_bundled_paths.py" --devices 0 --require-bundle
python "$scripts/verify_bundled_paths.py" --devices 1,0 --require-bundle
python "$scripts/verify_rank_inputs.py" --devices 0 --require-bundle
python "$scripts/verify_rank_inputs.py" --devices 1,0 --require-bundle
python "$scripts/verify_staged_inputs.py" --devices 0 --require-bundle
python "$scripts/verify_staged_inputs.py" --devices 1,0 --require-bundle
python "$scripts/verify_cupy_upload.py" --devices 0
python "$scripts/verify_cupy_upload.py" --devices 1,0
python "$scripts/verify_frozen_workflows.py" --devices 0
python "$scripts/verify_frozen_workflows.py" --devices 1,0
python "$scripts/verify_packed_weights.py" --devices 0
python "$scripts/verify_packed_weights.py" --devices 1 0
python "$scripts/verify_recycled_results.py" --devices 0
python "$scripts/verify_recycled_results.py" --devices 1,0
python "$scripts/verify_output_budget.py" --devices 0 --large
python "$scripts/verify_output_budget.py" --devices 1 0 --large
python "$scripts/verify_prefix_routes.py" --counts 1 2
python "$scripts/verify_local_sssp.py" --device 0
python "$scripts/verify_index_download.py" --device 0
```

The path test checks both the installed kernels and the runtime source
against SciPy. It includes split frontiers and guards around the queues.
The rank test compares row assignments, sink flags, normalized gathers,
restarts and final scaling to NumPy on non-default streams. The projection
test checks full FP64 histories and preliminary FP32 gathers against CPU
iteration. It checks the residual and dangling mass after each sweep,
including early termination. The staged test checks a partial range of rows,
including empty rows, hubs, FP32 gathers and graph capture. To verify
physical transport run the two-device paired snapshot test as well. Omit
`--require-bundle` to exercise a source installation or a device without a
matching image. A single-card machine should skip two-card commands.
See [CuPy RawModule](https://docs.cupy.dev/en/stable/reference/generated/cupy.RawModule.html)
and [CUDA fatbin targets](https://cmake.org/cmake/help/latest/prop_tgt/CUDA_FATBIN_COMPILATION.html).

The CuPy test compares complete columns after copying on the default and a
nonblocking stream, with explicit device selection, pool limits, capture and a
failed request for pinned memory. Its device indices follow CUDA visibility.

The prepared workflow checks compare live graphs against two runs of
the same frozen inputs. They cover both partition policies, labeled and
compact graphs, directed weak components, duplicate updates in a batch
and edits that introduce fractional costs.

The weight test checks exact distances against SciPy after a commit,
release, reload and restoration. It also checks earlier versions by
independent weighted PageRank residuals and holds the old answers until
after session close. Add `--require-packed` on an eligible host with
sufficient scratch space. The recycled-output test holds slices and a
memoryview across calls and reader destruction. On a Linux build with
mapping reuse enabled, pass `--require-reuse` to check the recycled bytes.

On Linux, a single-device snapshot may register a previously returned
private buffer for faster transfers. `--require-registration` on one GPU
checks registration and release for BFS, SSSP and PageRank. Run the
lifetime check in a fresh process. If a debugger or sanitizer retains
Python stack frames, arrays can legitimately remain live. For example,
run Compute Sanitizer with `--show-backtrace no` when checking exact
recycling, and keep its usual backtraces for numerical and CUDA checks.

The first result uses pageable memory. At most one buffer per reader and
192 MiB of payload across readers can be registered by this path. The
limit counts neither separate staging areas nor memory owned by other
libraries. Registrations end on eviction or reader release even when a
NumPy view is still live. User buffers are never registered. Unavailable
registration leaves the original synchronous result path intact.

The output-budget tests exercise private streams, bounded pinned memory,
strided input, dtype conversion and live views. Add `--require-local` or
`--require-pinned` to the last two commands respectively to require the
specialized routes on suitable hardware.

Run the following CPU checks from the source root with assertions enabled.

```sh
(
    set -eu
    out=$(mktemp -d)
    trap 'rm -f "$out/check" && rmdir "$out"' EXIT
    for name in byte_column weight_stream
    do
        c++ -std=c++11 -O2 -pthread -I cpp_easygraph/runtime \
            "scripts/gpu/verify_$name.cpp" cpp_easygraph/runtime/egmgpu_sha256.cpp \
            -o "$out/check"
        "$out/check"
    done
    c++ -std=c++11 -O2 -pthread -I cpp_easygraph/runtime \
        scripts/gpu/verify_wcc_exceptions.cpp -o "$out/check"
    "$out/check"
    c++ -std=c++11 -O2 -pthread -I cpp_easygraph/runtime \
        scripts/gpu/verify_reverse_edges.cpp -o "$out/check"
    "$out/check"
)
```

The byte column tests compare complete hashes, differences and copy-on-write
behavior against a dense float64 reference. They cover restoration of the
original base and concurrent dense readers. The stream test includes
truncation, invalid values and checksum failures. The component test checks
sparse and dense output decoding against canonical labels.
The reverse-edge test compares the portable and optimized checks for
undirected CSR, including missing arcs and unequal costs. Add OpenMP flags
and `-DEASYGRAPH_USE_OPENMP=1` to exercise concurrent row partitions.

## Reproduce the experimental conditions

Before timing, the benchmark scripts check whether enough compatible cards
are idle. `benchmark_state.py` requires the first requested logical IDs.
The other two scripts can choose any compatible idle IDs. Set
`CUDA_VISIBLE_DEVICES` to your allocation first.

Use the [published graph manifest](https://zenodo.org/records/24134345)
and verify the three SHA-256 digests for each of EP, LJ, OR, TW, IN, UK
and US. A matching node count and edge count cannot establish identity.
The weights are **w16-v1**, derived from the dataset ID and both endpoints
with seed 20261104. Compare the little-endian float64 bytes to the published
weight digest even when using a lossless compact input. Each undirected
pair has equal weight in the two stored orientations.

Point `--dataset` at an extracted directory. The benchmark verifies all
three published files **before** converting the weights. Supply your
source explicitly. The timings exclude loading, checking and conversion.
Use the small EP example to check a local installation first.

```sh
python "$scripts/benchmark_workflows.py" --dataset EP_soc-Epinions1 \
    --source 0 --counts 1 2 auto --ops bfs sssp wcc pr w1 --output ep.json
```

The report records the graph digests, logical placement for every call,
first and final output checks and separate timings for all repetitions.
Reference algorithms use host memory and can require several copies of
a large input. A width of `auto` may assign different widths within W1.

For repeated experiments, compute the host answers once with NumPy and
SciPy. The reference script imports no EasyGraph or CUDA code. It checks
the input digests before running. The PageRank vector is optional.

```sh
ep=EP_soc-Epinions1
python "$scripts/reference_answers.py" --dataset "$ep" --source 0 \
    --output answers.json --save-rank rank.npy
python "$scripts/benchmark_workflows.py" --dataset "$ep" --source 0 \
    --answers answers.json --rank-vector rank.npy \
    --counts 1 2 auto --ops bfs sssp wcc pr w1 --output checked-ep.json
```

`--answers` requires the same graph and source. It checks the full
SHA-256 of the first and last distance and label vectors against the CPU
results. Distances use little-endian float64 with positive infinity for
unreachable vertices. Labels use the minimum vertex in each component,
stored as little-endian int32. PageRank checks mass, nonnegativity and
the L1 residual on the original outgoing graph. Given `--rank-vector`,
it also checks the L1 difference from the saved vector. The tolerance is
the sum of the two residuals divided by `1 - 0.85`, plus `1e-11` for
rounding, from the contraction inequality. Results are recorded in
`cpu_comparisons`. Use a new path for each output.

| Question | Essential controls |
| --- | --- |
| Q1–Q2, runtime and scaling | Run BFS, SSSP, WCC and PageRank on the seven graphs at each available width. Compare the same source, labels, projection and host-visible result. Use damping 0.85 and check a global L1 residual of at most 1e-6. Measure complete requests separately from construction, kernel time and profiling overhead. |
| Q3, version changes | Compare rebuild, full payload upload and sparse patching. Check both leased and idle old versions. Verify transferred bytes, device copies and answers after each change. |
| Q4, reclamation | Record new input bytes, revisit time and peak retained bytes by policy. Keep the graph sequence identical. Include 128 requests at beta 0.25 and the 32-request budget sweep. |
| Q5, contributions | Compare maintenance, retention and return modes with the same request order and starting state. Check the full answers before interpreting timing differences. |
| Q6, successive requests | Run two cycles of W1 on IN and OR separately, W2 on IN and UK with 1e-4 of IN weights changed per cycle, and W3 on IN, UK and OR. The native W2/W3 budget uses beta 0.25. Keep starting graphs and update batches identical across runs. |
| Q7, extended application | Use the simple undirected unweighted EP projection. Compute effective size and constraint, select 32 candidates, rank by Wasserman–Faust closeness, then run BFS from the winner and compute components. Check ties, selected labels and the final outputs. |

The published scaling experiment uses eight RTX 4090D GPUs. A two-device
run tests local behavior and cannot establish four- or eight-device
scaling. Keep cold process, first request, warm median and whole workflow
measurements separate. Report failed validations and unavailable cells.

## Test verified file imports without a GPU

The optional `storage_dtype: uint8` field applies only to a float64 weight
column. `byte_size` counts decoded bytes. `ArrayFile.stored_bytes` gives
the physical file size. The importer hashes decoded values in bounded blocks and can
keep a byte base after verification. Its `bytes_read` counts file bytes and `bytes_hashed` counts
decoded little-endian bytes. The graph and view signatures match those of
a float64 file. Older manifest readers reject the additional field.
For cold-file comparisons, use separate test files, verify physical read
counts and alternate the order. Report cached imports separately.

Run `python -m pytest -q -rs tests/gpu/test_byte_partitions.py` for signed zero,
truncation, checksum failure, mixed storage after updates and native overlays.

From the repository root with a C++11 compiler, run the following checks.
They cover short reads, digest mismatches and numeric edge cases in the
same scalar and optional vectorized code used by the loader. The weight
suite also checks wraparound while a worker verifies the logical FP64
stream. Large, byte-compatible partitions keep a bounded staging buffer
and the packed column. Fractional weights and signed zero preserve the
exact binary64 values.

```sh
(
    set -e
    work=$(mktemp -d)
    trap 'rm -f "$work/verify_reader" && rmdir "$work"' EXIT
    for suite in stream_reader weight_stream; do
        c++ -std=c++11 -pthread -O2 -Icpp_easygraph/runtime \
            scripts/gpu/verify_"$suite".cpp \
            cpp_easygraph/runtime/egmgpu_sha256.cpp -o "$work/verify_reader"
        "$work/verify_reader"
    done
)
```

## Check the memory report

Run `python -m pytest -q -rs tests/gpu/test_allocation_report.py`.
The host checks cover a shared native inventory, the cooperative cache,
completed runs and accounting across both branches of parallel W1.
Two additional cases require the CUDA build and one or two available
devices. They exercise native weighted updates
with a resident PageRank vector. Report skips separately.

For a physical run also compare `sum(d.bytes for d in report.devices)`
against `run.cache["bytes"]` and the three disjoint categories against
each device total. Check `eg.gpu.memory_report(session)` against that
session's current inventory while it is open. Whole-device usage also
includes allocations outside the session.

## Verify the allocation decision without a GPU

```sh
python "$scripts/verify_allocation_model.py" --seed 31715 --cases 128
```

This independent enumeration generates active leases, catalog-only
blocks, multiple graph versions, dependent workspaces, shared workers
and returns inside and outside the 32-call history window. For every
requested holder subset it checks capacity and released allocation IDs.
For each online step it checks the generated choices, then updates the
inventory and recomputes demand. The output distinguishes infeasible
budgets, feasible budgets and decisions with minimum modeled loss.
`closure` uses the online menu in the paper. The additional
`closure_search` treatment checks the exact objective on small inventories.

To check the cooperative graph cache, replay two overlapping readers with
shared views and changing per-device limits. This independent model
recounts physical addresses for every candidate and computes demand with
exact fractions. It checks entries and bytes at completion and after the
other reader lets go. It also compares hit counts, refaults and remaining
leases. The default run varies the number of logical devices from one
to three. With `--devices`, each request touches every selected device
in shuffled order. Logical devices can have matching numeric allocation
addresses, distinct limits and nonconsecutive IDs. This checks ownership
and accounting on the CPU. It does not measure GPU execution or scaling.

Numeric node labels include
two pairs with equal Python hashes. The cache uses node positions to
distinguish them. For long selections it records an ordered digest or a
range in place of the label objects.

```sh
python "$scripts/verify_view_retention.py" --seed 9538 --cases 512
python "$scripts/verify_view_retention.py" --seed 9538 --cases 64 --devices 8
```

To also exercise native receipts, run the following on idle CUDA devices.

```sh
python "$scripts/benchmark_state.py" q4 --smoke --counts 1 2 --length 16 \
  --beta 0.25 --policy closure_search closure --output search.jsonl
```

## Measure maintenance, retention and repeated workflows

`benchmark_state.py` writes one JSON record per completed trial. Give each
invocation a new output file. Use `--counts 1 2` to compare the first one
and two allocated GPUs. Each process uses this logical device order. A
physical card's index can be different.

Start with a small check. `--check-inputs` only validates inputs on the
host. `--smoke` supplies synthetic graphs marked in each record. For the
published data, set `data` to the parent of the extracted directories.
A short name such as `IN` or the archive name starting with `IN_` works.

```sh
python "$scripts/benchmark_state.py" w2 --smoke --check-inputs
python "$scripts/benchmark_state.py" q3 --icde --data-root "$data" --graphs EP IN --check-inputs
```

On one allocated GPU, check the protocol with a small W2 run.

```sh
python "$scripts/benchmark_state.py" w2 --smoke --counts 1 --output smoke.jsonl
```

For Q3–Q5, `--icde` selects the paper request order, dynamic FP64 weights,
per-worker workspaces, uniform PageRank starts and no lookahead or weight
transfer cache. Check `icde` and `synthetic` in each record before grouping
results. Keep the default stress experiments separate.

The next commands run full GPU experiments. Some graphs require tens of
GiB of host memory. The checks need NumPy and SciPy. Each update uses
distinct edges drawn without replacement using NumPy seed 247. A selected
weight becomes `1 + (old % 16)`. In the directed EP and IN experiments
each edge occupies one stored position. The OR and US graphs retain their
published undirected orientation. If you request updates for these graphs,
the generator samples one edge per unordered pair. Both stored orientations
change together. A self-loop changes once. Transfer counts refer to stored
positions. Source vertices, seed and update generator are explicit
choices for this reproduction.

```sh
(
    set -eu
    measure_state() {
        task=$1
        file=$2
        shift 2
        python "$scripts/benchmark_state.py" "$task" --data-root "$data" \
            --counts 1 2 --output "$file.jsonl" "$@"
    }
    measure_state q3 actions --icde --graphs EP IN --trials 5
    measure_state q3seq maintenance --icde --length 20 --rho 1e-4
    for fraction in 0 1e-6 1e-4 1e-2
    do
        measure_state q3seq "change-$fraction" --icde --length 2 --rho "$fraction" --treatments patch full
    done
    measure_state reclaim release --icde --graphs EP IN --trials 5
    measure_state q4 pool --icde --length 128 --beta 0.25
    measure_state q4 budgets --icde --length 32 --beta 0 0.25 0.5 0.75 1 --policy closure closure_lru
    measure_state ablation return --icde
    measure_state factorial interaction --icde
    for task in w1-in w1-or w2 w3
    do
        measure_state "$task" "$task" --trials 3
    done
)
```

- Q3 checks the bytes sent after a weight change, protection of an old
  snapshot, reuse of unchanged inputs and numerical results for both
  versions. `q3seq` warms version 0 separately, then checks four queries
  after each update. The rebuild treatment clears native device state
  before each query. Run this script in its own process.
- Q4 visits US, OR, IN and UK in order, running BFS, SSSP, WCC and
  weighted PageRank on each. Record allocations and budgets per device.
  `none` releases all managed state after each request. `lru`,
  `closure_lru`, `gdsf` and `closure` select view LRU, closure LRU,
  demand per logical byte and allocation-aware retention respectively.
- Q5 runs the four combinations of maintenance and retention on W2 with
  legacy return, then the full configuration with owned output. The
  factorial experiment updates IN, UK and OR on each of eight rounds,
  for 24 updates and 96 queries per configuration.
- Q6 runs two cycles of each workload in Table VII. W2 and W3 use beta 0.25.

Keep request order, graph versions, device count and budget fraction
fixed when comparing representations. Use a new file for each variant.
Omit `--icde` for alternative PageRank starts, static SSSP, extra retention
policies and the lookahead comparison below.

- Use `python "$scripts/verify_digest_traffic.py" --devices 0` to compare
  host and device hashes, then check that the second call records zero
  digest traffic. The test includes a short final page and checks both
  weighted and unweighted results. For an independent check, build the verifier
  from the repository root on a CUDA host. Select your GPU architecture
  in the compiler command. With two allocated devices, `1 0` runs on
  logical device 1 and checks that device 0 is restored.

  ```sh
  out="$(mktemp -d)/verify-pages"
  g=gpu_easygraph/runtime
  c=cpp_easygraph/runtime
  nvcc -std=c++17 -O3 -arch=sm_89 -DEGGPU_SHA256_PORTABLE \
      -I"$c" -I"$g" scripts/gpu/verify_column_digest.cu \
      "$g/pagerank_range_transpose.cu" "$c/egmgpu_sha256.cpp" \
      "$g/partitioned_pagerank_reference.cpp" -lcusparse -o "$out"
  "$out" 1 0
  nvcc -std=c++17 -O3 -arch=sm_89 -DEGGPU_SHA256_PORTABLE \
      -I"$c" -I"$g" scripts/gpu/verify_converted_pages.cu \
      "$g/pagerank_cusparse_transpose.cpp" "$g/pagerank_range_transpose.cu" "$c/egmgpu_sha256.cpp" \
      "$g/partitioned_pagerank_reference.cpp" -lcusparse -o "$out-converted"
  "$out-converted" 1 0
  ```

  The second test hashes the full output of a single-device conversion.
  It reuses the digest holder while toggling both columns. Check all 12
  cases against portable SHA-256, including inputs just below the size
  threshold and partially filled pages. Reversed device order in the
  public API is covered by this command.

  ```sh
  python "$scripts/verify_digest_traffic.py" --devices 1 0
  ```

- Add `--commit-digest overlay` to `q3seq`, `w2`, `ablation` or
  `factorial` to identify a sparse version by its base and replacements.
  Compare with `--commit-digest flat`. Compare returned vectors across
  schemes. The input identity hashes intentionally use different formats.
- For `q3seq`, compare `--rank-start uniform`, `--rank-start previous` and
  `--rank-start resident`.
  Check the original query separately. On subsequent versions compare
  iteration counts, the independent weighted PageRank residual, seed
  transfer bytes and total elapsed time including initialization. The
  benchmark's default is uniform. Keep the same batches and commit mode.
  Use `python scripts/gpu/verify_rank_start.py --devices 0` or pass two
  logical IDs to also check ownership order, frozen input, sinks, invalid
  vectors and the full Q3 workflow against CPU references.
  On the same assigned devices, run `verify_resident_rank.py` to exercise
  eviction, concurrent requests and invalid continuations.
  `verify_rank_totals.py` protects an old reader during updates.
  `verify_rank_promotion.py` compares three sizes near the activation
  threshold with automatic, forced and disabled row sharing.
  Use `OMP_WAIT_POLICY=PASSIVE python scripts/gpu/verify_halo_updates.py --devices 0 1`
  for the CPU staging routes on an assigned pair with at least 16 CPUs.
  Repeat with the ordinals reversed. Each script accepts `--devices 0`.
  For independent verification of the maps without CUDA, compile
  `scripts/gpu/verify_halo_maps.cpp` with `-std=c++17 -Igpu_easygraph/runtime`.
  The eight-way fixtures use logical partitions on the host.
- For the read-only Q4 sequence add `--static-sssp f64`, `--static-sssp u8`
  or `--static-sssp u8-bound`. All three select the static partitioned
  session. The last two require a certificate for exact byte weights
  and 32-bit distances. The first two use delta 16. The third uses one
  plus the certified upper bound on finite distances. Record the actual
  per-device budget in bytes as well as beta. The benchmark uses the
  same full-precision input manifests to set the budget in all modes.
  A smaller device representation can therefore retain more views.
- To include two more Q4 retention strategies, pass `closure_refault`
  and `closure_search` in the `--policy` list. Report the selected mode
  alongside the five original policies.

`native_total_ms` sums session setup, measured calls and session close.
For `q3seq --icde`, report `warmup_ms` separately. Missing input mapping
counts are unknown. `build_graph_ms` and `prepare_inputs_ms` are separate. Verification time
is excluded. The path checker verifies every edge inequality and an
attaining predecessor for each reached vertex, which proves exact distances
for the positive w16 weights. The rank check uses the original outgoing
rows and current weights. The WCC check compares every label to the minimum
vertex of its weak component. A previously verified digest is reusable
only within one graph, operation and applicable version. The raw native
output digest is `sha`. To compare across public, native and CPU runs,
`canonical_sha` hashes little-endian int32 for the verified minimum vertex
labels and float64 for the other vectors. Compare paths and labels exactly
at matching graph versions. Compare ranks by residual or L1 error.

### Compare retention with and without lookahead

These extra runs use the same Q4 stress sequence and host transfer budget.
Vary only how many future queries `Session.sequence` can use for retention.

```sh
python "$scripts/benchmark_state.py" q4 --data-root "$data" --counts 1 2 \
    --length 32 --beta 1 --lookahead 0 --transfer-cache-mib 192 --output stream-now.jsonl
python "$scripts/benchmark_state.py" q4 --data-root "$data" --counts 1 2 \
    --length 32 --beta 1 --lookahead 32 --transfer-cache-mib 192 --output stream-next.jsonl
```

Both runs check all returned arrays. Compare the `new_view_input_bytes`
sum, actual weight traffic counters, eviction counts, and end-to-end
time separately. A view can reuse a physical allocation. These input
sizes do not measure the bytes on the PCIe bus. The transfer cache is a
separate host-memory allowance per worker. Leave it at zero for the
uncompressed control. Record these options separately from the paper
settings.

## Verify lossless uploads

Run the host and device probes from the checkout root. Keep each output in
a local build directory. Choose the CUDA architecture and the visible device
indices for the machine being tested.

```bash
mkdir -p build/verify
c++ -O2 -std=c++17 -Icpp_easygraph/runtime scripts/gpu/verify_weight_transfer.cpp -o build/verify/weights
build/verify/weights
nvcc -O2 -std=c++17 -arch=native -Icpp_easygraph/runtime \
  scripts/gpu/verify_weight_device.cu gpu_easygraph/runtime/dynamic_weight_scatter.cu \
  -o build/verify/expand
compute-sanitizer --tool memcheck --error-exitcode 1 build/verify/expand 0
python scripts/gpu/verify_weight_transfers.py --counts 1 2
```

The device probe compares all restored FP64 words before and after fractional
edits, including sentinel words, odd tails and transfers that exceed the
scratch tile. The session probe compares SSSP and weighted PageRank,
checks old versions and verifies behavior with insufficient capacity.
Use only `--counts 1` if a single device is visible.

## Verify the EP-U application

Install the optional `igraph` Python package in the experiment environment
for the independent reference. The script checks both all-node metrics,
the 32 candidates in order, their closeness scores, the winner, all BFS
distances and every component label. The input projection, device inspection
and igraph checks are outside the GPU timers.

```sh
ep="$data/EP_soc-Epinions1"
python "$scripts/benchmark_brokers.py" --dataset "$ep" --reference-only
python "$scripts/benchmark_brokers.py" --dataset "$ep" --count 1 --output shared.json
python "$scripts/benchmark_brokers.py" --dataset "$ep" --count 1 --rebuild --output rebuild.json
```

Q7 uses the public `eg.gpu.brokers(G, output="array", profile=True)`
call. The rebuild control creates a fresh CSR graph for each of the three
stages and disables retention. Both runs use identical selection and
ranking code. Separate the graph setup and first application time from
the median after two warm-up calls. Each sample also lists the four
operator times, actual devices, backends and available input byte counters.
The total includes selection, sorting and orchestration between stages.
`reference` describes the igraph answer. Each sample's `result` records
its actual ranking, winner, full distance and component hashes, and the
maximum absolute errors of both brokerage metrics. A maximum tolerance
fraction above one fails verification. All validation runs outside the timer.

### Core numbers and shared traversal space

Run `verify_core_layout.py --devices 0` from the scripts directory with
the built package on the import path. Repeat with `--cupy` for the CUDA
Python path and with `--cupy --devices 1 0` on an assigned pair. Add
`--waves` to cover narrow peeling waves and larger structures. Each case
compares every core number with a heap-based CPU implementation before and
after a second operator. It also checks an ordinary graph after mutation.

For a CUDA memory check on the smallest layouts, invoke
`compute-sanitizer --tool memcheck --error-exitcode 1 python verify_core_layout.py --devices 0`.
Repeat with `synccheck` and `initcheck`. Compare the output rows as well as the exit codes.

### Compact metric correctness

From the checkout, with the matching CUDA package installed and one
allocated GPU visible, run the following files in a fresh process.

```bash
python -m pytest -q -rs --import-mode=importlib tests/gpu/test_{compiled_metrics,result_list,core_bounds}.py
```

Check for skipped GPU tests. The cases cover fused and independent
centralities, arbitrary ego output order at degrees 128, 129 and 512,
updates to tied forest weights, attribute ownership after copying and
serialization, malformed native inputs and disconnected core numbers.
Run a second time under `compute-sanitizer --tool memcheck --error-exitcode 1`
when testing a new CUDA build. A Python result alone does not check
device memory safety.

For eligible undirected graphs, the peeling kernel can certify a prefix
or suffix or tighten upper bounds with a local h-index update. It accepts
a fixed point only after every vertex agrees. An unfinished iteration
returns to exact peeling. The update follows the distributed
[core decomposition recurrence](https://arxiv.org/abs/1103.5320).
Use the device and host tests above to compare complete vectors. For weak
components compare every vertex's minimum reachable label after ignoring
edge direction, including isolated vertices and one-sided rows.

### Two-card distance transfers

Run `python scripts/gpu/verify_path_merge.py --devices 0 1` with two
assigned cards. The check forces the host route on non-default streams
and covers both orders, uneven ranges, marker collisions, overflow
in only one direction and full-precision retries. It compares every
distance with an independent host minimum.
