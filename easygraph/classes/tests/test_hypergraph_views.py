"""Cross-check structural and tensor views after group edits and device moves."""

import numpy as np
import pytest

import easygraph as eg

from easygraph.utils.exception import EasyGraphError


torch = pytest.importorskip("torch")


def _dense(n, edges, dtype=torch.float32):
    result = torch.zeros(n, len(edges), dtype=dtype)
    for i, members in enumerate(edges):
        result[list(members), i] = 1
    return result


def _assert_graph(h, edges, weights):
    expected = _dense(h.num_v, edges)
    assert h.num_e == len(edges)
    assert list(map(list, h.e[0])) == edges
    assert h.e[1] == weights
    torch.testing.assert_close(h.H.to_dense().cpu(), expected)
    torch.testing.assert_close(h.H_T.to_dense().cpu(), expected.T)
    np.testing.assert_array_equal(h.incidence_matrix.toarray(), expected.numpy())
    assert h.deg_v == expected.sum(1).tolist()
    assert h.deg_e == expected.sum(0).tolist()
    assert h.deg_v_dict == dict(enumerate(h.deg_v))
    for i in range(h.num_v):
        wanted = [j for j, e in enumerate(edges) if i in e]
        assert h.n_e_dict[i] == h.nbr_e(i) == h.N_e(i).tolist() == wanted
    for j, e in enumerate(edges):
        assert h.nbr_v(j) == h.N_v(j).tolist() == e


def test_group_order_and_sparse_invalidation():
    h = eg.Hypergraph(7)
    records = [{"label": "A"}]
    h.add_hyperedges([[2, 0, 2]], e_weight=2, e_property=records, group_name="left")
    assert records == [{"label": "A"}]
    h.add_hyperedges([2, 0], e_weight=0, e_property={"size": 3}, group_name="left")
    assert h.e[2] == [{"label": "A", "size": 3}]
    h.add_hyperedges([[2, 4], [4, 5]], e_weight=[1, 2], group_name="right")
    _assert_graph(h, [[0, 2], [2, 4], [4, 5]], [2.0, 1.0, 2.0])
    h.get_clique_expansion()
    assert h.distance(0, 5) == 3
    assert h.nbr_e_of_group(2, "right") == [0]
    h.add_hyperedges([1, 4], e_weight=3, group_name="left")
    h.add_hyperedges([2, 4], e_weight=5, group_name="left")
    h.add_hyperedges([4, 2], e_weight=1, group_name="left", merge_op="sum")
    _assert_graph(
        h, [[0, 2], [1, 4], [2, 4], [2, 4], [4, 5]], [2.0, 3.0, 6.0, 1.0, 2.0]
    )
    assert h.adjacency_matrix(weight=True)[2, 4] == 2
    assert h.edge_distance(2, 3, s=2) == 1
    saved = h.state_dict
    copies = [h.clone(), eg.Hypergraph.from_state_dict(saved), h.drop_hyperedges(0)]
    h.remove_hyperedges([2, 4])
    _assert_graph(h, [[0, 2], [1, 4], [4, 5]], [2.0, 3.0, 2.0])
    assert h.distance(0, 5) == float("inf")
    for other in copies:
        assert other.num_e == 5
        assert other.get_clique_expansion(s=2).number_of_edges() == 1
    h.remove_group("left")
    _assert_graph(h, [[4, 5]], [2.0])
    h.add_hyperedges([5, 6], group_name="new")
    _assert_graph(h.drop_hyperedges_of_group("right", 1), [[5, 6]], [1.0])
    h.clear()
    _assert_graph(h, [], [])
    h.add_hyperedges([[2, 1]])
    _assert_graph(h, [[1, 2]], [1.0])


def test_invalid_batch_does_not_leak_partial_state():
    h = eg.Hypergraph(4, e_list=[[1, 2]])
    for batch in ([[0], [4]], [[0], [-1]], [[0], [2.0]]):
        with pytest.raises(EasyGraphError):
            h.add_hyperedges(batch)
    with pytest.raises((TypeError, ValueError)):
        h.add_hyperedges([[0], [3]], e_weight=[0.5, "bad"])
    _assert_graph(h, [[1, 2]], [1.0])


def test_weighted_thresholds_cache_and_walks():
    h = eg.Hypergraph(
        7, e_list=[[0, 1, 2], [1, 2, 3], [3, 4], [5]], e_weight=[0.5, 2.0, 3.0, 0.25]
    )
    line = h.get_linegraph()
    assert set(line.nodes) == set(range(4))
    assert line[0][1]["weight"] == 2 and line[1][2]["weight"] == 1
    assert line.number_of_edges() == 2
    line.add_edge(0, 3)
    assert not h.get_linegraph().has_edge(0, 3)
    clique = h.get_clique_expansion()
    assert set(clique.nodes) == set(range(7))
    assert clique[1][2]["weight"] == 2
    clique.remove_edge(1, 2)
    assert h.get_clique_expansion().has_edge(1, 2)
    assert h.get_clique_expansion(s=2).number_of_edges() == 1
    assert h.get_linegraph(s=2).number_of_edges() == 1
    assert h.edge_distance(0, 2) == 2
    assert h.edge_distance(0, 2, 2) == float("inf")
    assert h.distance(1, 2, 2) == 1
    assert h.distance(0, 4) == 3
    assert h.distance(0) == {0: 0, 1: 1, 2: 1, 3: 2, 4: 3}
    assert h.neighbor_of_node(3) == [1, 2, 4]
    assert list(h.s_connected_components(2, edges=False)) == [{1, 2}]
    assert list(h.s_connected_components(2)) == [{0, 1}]
    assert list(h.s_connected_components(return_singletons=True)) == [{0, 1, 2}, {3}]
    for fun in (h.diameter, h.edge_diameter):
        with pytest.raises(EasyGraphError):
            fun()
    for fun in (h.adjacency_matrix, h.edge_adjacency_matrix):
        with pytest.raises(ValueError):
            fun(s=0)
    h = eg.Hypergraph(4, e_list=[[0, 1], [1, 2], [2, 3]])
    assert h.diameter() == 3 and h.edge_diameter() == 2


def test_projection_against_dense_reference():
    rng = np.random.default_rng(207)
    n = 36
    edges = [rng.choice(n, k, replace=False).tolist() for k in range(1, 30)]
    h = eg.Hypergraph(n, e_list=edges)
    m = _dense(n, edges).numpy()
    for s in (1, 4, 2, 9, 100, 1):
        for weighted in (False, True):
            for matrix, dense in [
                (h.adjacency_matrix, m @ m.T),
                (h.edge_adjacency_matrix, m.T @ m),
            ]:
                a = matrix(s=s, weight=weighted)
                np.fill_diagonal(dense, 0)
                expected = np.where(dense >= s, dense if weighted else 1, 0)
                np.testing.assert_array_equal(a.toarray(), expected)
                assert a.nnz == np.count_nonzero(expected)


def test_star_edge_metadata_uses_the_original_edge():
    h = eg.Hypergraph(5, e_list=[[1, 3, 4]], e_weight=6, e_property=[{"color": "blue"}])
    star = h.get_star_expansion()
    for v in (1, 3, 4):
        assert star[5][v]["weight"] == 2
        assert star[5][v]["edge_property"] == {"color": "blue"}


def _nonzero_inverse(degree):
    return torch.where(degree > 0, 1 / degree, 0)


def _check_matrices(h, device, group, edges, weights):
    def view(name, *args, **kw):
        if group is not None:
            return getattr(h, name + "_of_group")(group, *args, **kw)
        method = getattr(h, name)
        return method(*args, **kw) if args or kw else method

    mat = _dense(h.num_v, edges)
    dv = mat.sum(1)
    de = mat.sum(0)
    inv_v = _nonzero_inverse(dv)
    inv_e = _nonzero_inverse(de)
    w = torch.tensor(weights, dtype=mat.dtype)
    op = (mat * (w * inv_e)) @ mat.T
    prop = inv_v.sqrt()[:, None] * op * inv_v.sqrt()
    eye = torch.eye(h.num_v)
    lap = eye - prop
    rw = eye - inv_v[:, None] * op
    x = torch.linspace(-0.5, 1, 3 * h.num_v).reshape(h.num_v, 3)
    smooth = view("smoothing_with_HGNN", x.to(device))
    assert smooth.device == device
    torch.testing.assert_close(smooth.cpu(), prop @ x)
    for key, expected in {
        "H": mat,
        "H_T": mat.T,
        "D_v": dv.diag(),
        "D_v_neg_1": inv_v.diag(),
        "D_v_neg_1_2": inv_v.sqrt().diag(),
        "D_e": de.diag(),
        "D_e_neg_1": inv_e.diag(),
        "W_e": w.diag(),
        "L_sym": lap,
        "L_rw": rw,
        "L_HGNN": prop,
    }.items():
        tensor = view(key)
        assert tensor.device == device, key
        torch.testing.assert_close(tensor.to_dense().cpu(), expected)
    torch.testing.assert_close(
        view("smoothing_with_HGNN", x, drop_rate=1.0).cpu(), torch.zeros_like(x)
    )
    torch.testing.assert_close(
        view("v2v", x, aggr="sum").cpu(), mat @ ((w[:, None]) * (mat.T @ x))
    )
    torch.testing.assert_close(
        view("v2v", x, aggr="mean").cpu(), inv_v[:, None] * (op @ x)
    )
    for direction, m in (("v2e", mat.T), ("e2v", mat)):
        z = torch.arange(m.shape[1] * 2, dtype=torch.float32).reshape(-1, 2) / 10.0
        src = view(direction + "_src").cpu()
        dst = view(direction + "_dst").cpu()
        weights = torch.linspace(0, 1.7, len(src))
        p = torch.zeros_like(m)
        p[dst, src] = weights
        total = p.sum(1)
        mean = _nonzero_inverse(total)[:, None] * (p @ z)
        value = view(
            direction + "_aggregation",
            z,
            aggr="mean",
            **{direction + "_weight": weights},
        )
        torch.testing.assert_close(value.cpu(), mean)


def _exercise_devices(devices):
    left = [[0, 1], [1, 2], [1, 3, 4]]
    right = [[1, 3], [0, 4, 5]]
    h = eg.Hypergraph(7, e_list=left, e_weight=[0.5, 1.0, 3.0], device=devices[0])
    h.add_hyperedges(right, e_weight=[0.25, 2.0], group_name="alt")
    h.ndata["x"] = torch.arange(7, device=devices[0])
    for name in devices:
        device = torch.device(name)
        assert h.to(device) is h
        assert h.device == device and h.ndata["x"].device == device
        _check_matrices(h, device, None, left + right, [0.5, 1.0, 3.0, 0.25, 2.0])
        _check_matrices(h, device, "main", left, [0.5, 1.0, 3.0])
        _check_matrices(h, device, "alt", right, [0.25, 2.0])
        assert h.N_v(3).tolist() == [1, 3]
        assert h.N_e(1).tolist() == [0, 1, 2, 3]
    h.remove_hyperedges(right, group_name="alt")
    _check_matrices(h, h.device, "alt", [], [])


def test_canonical_matrices_and_weighted_messages():
    _exercise_devices(["cpu"])
    _check_matrices(eg.Hypergraph(4), torch.device("cpu"), None, [], [])


@pytest.mark.gpu
def test_hypergraph_device_round_trip():
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")
    device = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
    _exercise_devices(["cpu", device, "cuda:0", "cpu"])
    _exercise_devices([device])
    with torch.cuda.device(device):
        h = eg.Hypergraph(3, e_list=[[0, 1]], device="cuda")
        assert h.H.device == torch.device(device)
    with torch.cuda.device(0):
        assert h.W_e.device == h.H.device == torch.device(device)


@pytest.mark.parametrize("group", [None, "alt"])
def test_factored_smoothing_gradient(group):
    edges = [[0, 1, 2], [2, 4], [0, 2, 3]]
    weights = [0.3, 2.0, 0.75]
    h = eg.Hypergraph(6)
    h.add_hyperedges(edges, e_weight=weights, group_name="alt")
    x = torch.randn((6, 7), dtype=torch.float64, requires_grad=True)
    if group is None:
        out = h.smoothing_with_HGNN(x)
    else:
        out = h.smoothing_with_HGNN_of_group(group, x)
    mat = _dense(6, edges, torch.float64)
    scale = _nonzero_inverse(mat.sum(1)).sqrt()
    w = torch.tensor(weights, dtype=mat.dtype) / mat.sum(0)
    expected = scale[:, None] * (mat @ (w[:, None] * (mat.T @ (scale[:, None] * x))))
    torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-6)
    actual_grad = torch.autograd.grad(out.square().sum(), x)[0]
    expected_grad = torch.autograd.grad(expected.square().sum(), x)[0]
    torch.testing.assert_close(actual_grad, expected_grad, atol=1e-6, rtol=1e-6)
    assert "L_HGNN" not in h.cache and "L_HGNN" not in h.group_cache["alt"]


def test_large_single_hyperedge_queries_have_linear_storage():
    n = 50001
    h = eg.Hypergraph(n, e_list=[list(range(n))])
    x = torch.ones(n, 2)
    out = h.smoothing_with_HGNN(x)
    torch.testing.assert_close(out, x)
    assert h.distance(0, n - 1) == 1
    assert h.diameter() == 1
    assert len(h.neighbor_of_node(0)) == n - 1
    assert len(next(h.s_connected_components(edges=False))) == n
    assert not {"L_HGNN", "adjacency_matrix", "clique_expansion"}.intersection(h.cache)


@pytest.mark.gpu
@pytest.mark.parametrize("size", [3, 33, 50001])
def test_hgnn_cuda_plan_updates_dtype_and_backward(size):
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")
    device = torch.device("cuda", torch.cuda.device_count() - 1)
    h = eg.Hypergraph(
        size + 2, e_list=[list(range(size))], e_weight=[1.5], device=device
    )
    for dtype in (torch.float32, torch.float64, torch.float32):
        # Exercise non-contiguous input and an isolated vertex.
        x = (
            torch.linspace(-0.3, 0.9, 3 * (size + 2), device=device, dtype=dtype)
            .view(3, -1)
            .T.requires_grad_()
        )
        y = h.smoothing_with_HGNN(x)
        expected = x[:size].mean(0, keepdim=True) * 1.5
        torch.testing.assert_close(
            y[:size], expected.expand(size, -1), rtol=2e-5, atol=8e-6
        )
        assert not y[size:].count_nonzero()
        gradient = torch.autograd.grad(y.sum(), x)[0]
        torch.testing.assert_close(
            gradient[:size], torch.full_like(x[:size], 1.5), rtol=2e-5, atol=8e-6
        )
        assert not gradient[size:].count_nonzero()
    h.remove_hyperedges([list(range(size))])
    h.add_hyperedges([0, 1], e_weight=2.0)
    z = h.smoothing_with_HGNN(x)
    torch.testing.assert_close(z[:2], x[:2].sum(0).expand(2, -1))
    assert not z[2:].count_nonzero()


def test_incidence_diameter_matches_projected_all_pairs():
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import shortest_path

    rng = np.random.default_rng(2142)
    for _ in range(12):
        n = 16
        k = rng.integers(2, 8, size=20)
        edges = [rng.choice(n, s, replace=False).tolist() for s in k]
        h = eg.Hypergraph(n, e_list=edges)
        m = _dense(n, h.e[0]).numpy()
        for threshold in (1, 2, 3):
            for query, common in ((h.diameter, m @ m.T), (h.edge_diameter, m.T @ m)):
                connected = common >= threshold
                np.fill_diagonal(connected, False)
                paths = shortest_path(
                    csr_matrix(connected), unweighted=True, directed=False
                )
                if np.isfinite(paths).all():
                    assert query(s=threshold) == int(paths.max())
                else:
                    with pytest.raises(EasyGraphError):
                        query(s=threshold)
    empty = eg.Hypergraph(2)
    with pytest.raises(EasyGraphError):
        empty.edge_diameter()
    with pytest.raises(EasyGraphError):
        empty.diameter()
    assert eg.Hypergraph(1).diameter() == 0
