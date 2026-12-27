# PyTorch hypergraphs on CPU and CUDA

For `Hypergraph`, install the optional [PyTorch](https://pytorch.org/get-started/locally/)
build for your device.
The structural queries below use CPU incidence data. Feature smoothing and
message passing run on the single PyTorch device selected by `h.to(device)`.
They work without CuPy.

The example uses the CPU unless PyTorch supports CUDA and
`eg.gpu.info().available` lists a compatible, confirmed idle GPU.
That list can be empty even when PyTorch sees CUDA, for example if CuPy
is missing, the GPU architecture is unsupported or the load is unknown.
If your process has been assigned logical GPU 0, replace the two lines
that set `available` and `device` with `device = torch.device("cuda:0")`
to require CUDA directly through PyTorch. Check `y.device` after smoothing.

```python
import easygraph as eg
import torch

h = eg.Hypergraph(6, e_list=[[0, 1, 2], [1, 2, 3]], e_weight=[0.5, 1.0])
h.add_hyperedges([3, 4], group_name="later")
assert h.distance(0, 4) == 3
assert h.edge_distance(0, 2) == 2
assert h.get_clique_expansion(s=2)[1][2]["weight"] == 2
assert h.get_linegraph(s=2)[0][1]["weight"] == 2
assert h.neighbor_of_node(5) == []

available = eg.gpu.info().available if torch.cuda.is_available() else ()
device = torch.device(f"cuda:{available[0]}" if available else "cpu")
h.to(device)
x = torch.randn(6, 4, device=device, requires_grad=True)
y = h.smoothing_with_HGNN(x)
z = h.smoothing_with_HGNN_of_group("later", x)
print(y.device)
assert y.device == z.device == x.device == device
assert y.shape == z.shape == x.shape
assert torch.equal(z[3], z[4])
torch.testing.assert_close(z[3], x[3:5].mean(dim=0))
y.square().sum().backward()
assert x.grad.device == device and torch.isfinite(x.grad).all()
```

## Identity and updates

A vertex ID is an integer in `range(h.num_v)`. Memberships are unique inside each hyperedge. Equivalent sets in the same group merge under `merge_op`. If a later property has the same key, its value replaces the earlier one. Separate groups can contain the same members. Global hyperedge positions follow group order and then insertion order inside a group. Re-read positional IDs after adding or removing edges. An example is `h.nbr_e(vertex)`. A group query uses local positions.

`H` is the vertex by hyperedge incidence tensor. Its transpose and the public source and destination index vectors follow their respective sparse tensor coordinate orders. Read these vectors before passing a custom per-connection weight. Changes to the structure invalidate global views and the affected group. Use the public editing methods. Treat returned sparse tensors and cached matrices as read-only.

## Memory and arithmetic

- A clique expansion links distinct vertices sharing at least `s` edges. A line graph links distinct edges sharing at least `s` vertices. With `weight=True` the edge stores the overlap count. This count is independent of the weight used for feature propagation.
- A single shared hyperedge suffices for an ordinary vertex step. At `s=1`, distances, components and diameter can traverse the bipartite incidence graph without forming the clique or line graph. Larger thresholds use the thresholded pair counts. Distances to unreachable targets are infinite. Diameter requires a nonempty connected projection.
- `v2v` supports separate reductions for the two directions. A custom weighted mean divides by the sum of incoming connection weights, and returns zero when that sum is zero.
- `h.to(device)` moves cached tensors and tensor-valued entries of `ndata`. It also sets the device for future queries. Put the features on the same device before the timed region to avoid input copies. An explicitly selected GPU must be available to the caller.

### HGNN smoothing with large hyperedges

To avoid building a large vertex-by-vertex operator, pass a **dense,
two-dimensional** feature tensor (`x.layout == torch.strided`, one row per
vertex) to `h.smoothing_with_HGNN(x)` and keep `drop_rate=0`. The same
conditions apply to `smoothing_with_HGNN_of_group`.

Sparse COO features still work, but even at zero dropout they first build
and cache `L_HGNN`. Nonzero operator dropout also takes this path. A single
unit-weight hyperedge with 512 members has just 512 incidences, yet its
operator has 512 × 512 = 262,144 nonzero entries. Budget for this quadratic
cost when using sparse features, requesting the operator explicitly or
forming a clique expansion.

With dense features and zero dropout, smoothing computes `A (B x)` with
`A = Dv^(-1/2) H` and `B = We De^(-1) H.T Dv^(-1/2)`. Degrees count
incidences. Empty rows have inverse degree zero. CUDA reuses two pre-scaled
CSR factors for FP32 and FP64 while the group and dtype stay unchanged.
For small products CUDA can combine them when the sum of squared hyperedge
sizes is at most both 65,536 and eight times the incidence count. Each
call computes fresh features and supports backpropagation.
