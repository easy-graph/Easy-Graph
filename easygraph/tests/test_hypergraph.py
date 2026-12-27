"""Small numerical checks for hypergraph construction and propagation."""

import math

import pytest

import easygraph as eg


torch = pytest.importorskip("torch")


@pytest.mark.parametrize("labels", [(2, 0, 1), (70, -2, 9), ("z", "isolated", "a")])
def test_append_graph_uses_vertex_positions_and_each_edge_once(labels):
    g = eg.Graph()
    g.add_nodes_from(labels)
    g.add_edge(labels[2], labels[0], weight=3)
    g.add_edge(labels[2], labels[2], weight=2)
    h = eg.Hypergraph(3, e_list=[[0]])
    h.add_hyperedges_from_graph(g, group_name="added")
    expected = ([(0, 2), (2,)], [3, 2])
    assert h.e_of_group("added")[:2] == eg.Hypergraph.from_graph(g).e[:2] == expected
    assert h.nbr_e(1) == [] and h.nbr_e(2) == [1, 2]
    h.add_hyperedges_from_graph(g, group_name="added")
    assert h.e[1] == [1, 6, 4]

    multi = eg.MultiGraph()
    multi.add_nodes_from(labels)
    multi.add_edge(labels[0], labels[2], key="a", weight=3)
    multi.add_edge(labels[2], labels[0], key="b", weight=5)
    h.add_hyperedges_from_graph(multi, group_name="parallel")
    assert h.e_of_group("parallel")[:2] == ([(0, 2)], [8])


def test_knn_centers_and_messages():
    x = torch.tensor([[0.0], [1.0], [4.0]])
    for features in (x, torch.zeros_like(x)):
        h = eg.Hypergraph.from_feature_kNN(features, 1)
        torch.testing.assert_close(h.H.to_dense(), torch.eye(3))
        torch.testing.assert_close(h.v2v(x), x)
        h.add_hyperedges_from_feature_kNN(features, 1, group_name="other")
        torch.testing.assert_close(h.H_of_group("other").to_dense(), torch.eye(3))
        torch.testing.assert_close(h.v2v_of_group("other", x), x)
    h = eg.Hypergraph.from_feature_kNN(x, 2)
    assert h.e[0] == [(0, 1), (1, 2)]
    h.add_hyperedges_from_feature_kNN(torch.zeros_like(x), 2, group_name="tied")
    assert min(h.deg_v_of_group("tied")) >= 1


@pytest.mark.parametrize("group", [None, "main"])
def test_aggregation_dropout_keeps_zero_logits_and_empty_rows(group, monkeypatch):
    # This incidence matrix is symmetric, so both directions have the same oracle.
    h = eg.Hypergraph(3, e_list=[[0, 1, 2], [0, 1], [0]])
    if group is None:
        methods = (h.v2e_aggregation, h.e2v_aggregation)
        args = ()
    else:
        h.add_hyperedges([2], group_name="other")
        methods = (h.v2e_aggregation_of_group, h.e2v_aggregation_of_group)
        args = (group,)
    x = torch.tensor([[2.0], [4.0], [8.0]], requires_grad=True)
    scores = torch.tensor([0.0, 9.0, math.log(3), 5.0, -1.0, 0.0], requires_grad=True)
    draws = torch.tensor([0.9, 0.1, 0.8, 0.2, 0.3, 0.7])
    monkeypatch.setattr(torch, "rand", lambda n, **kwargs: draws.to(**kwargs))
    for reduce in methods:
        # Only sources 0 and 2 survive in the first row. The second loses both.
        for weights in (None, torch.ones(6)):
            mean = reduce(*args, x, "mean", weights, drop_rate=0.5)
            torch.testing.assert_close(mean, torch.tensor([[5.0], [0.0], [2.0]]))
        dropped = reduce(*args, x, "softmax_then_sum", drop_rate=1)
        torch.testing.assert_close(dropped, torch.zeros_like(x))
        y = reduce(*args, x, "softmax_then_sum", scores, drop_rate=0.5)
        torch.testing.assert_close(y, torch.tensor([[6.5], [0.0], [2.0]]))
        dx, ds = torch.autograd.grad(y.sum(), (x, scores))
        torch.testing.assert_close(dx, torch.tensor([[1.25], [0.0], [0.75]]))
        torch.testing.assert_close(ds, torch.tensor([-1.125, 0, 1.125, 0, 0, 0]))
        torch.testing.assert_close(
            reduce(*args, x, "softmax_then_sum"), torch.tensor([[14 / 3], [3.0], [2.0]])
        )


def test_live_weights_invalidate_global_and_group_views():
    h = eg.Hypergraph(3, e_list=[[2]], e_weight=2)
    h.add_hyperedges([0, 1], group_name="pair", e_property={"color": "blue"})
    x = torch.tensor([[2.0], [4.0], [5.0]])

    def check(hg, weight):
        w = torch.tensor([2.0, weight])
        assert hg.e[1] == w.tolist()
        torch.testing.assert_close(hg.W_e.to_dense(), w.diag())
        torch.testing.assert_close(hg.W_e_of_group("pair").to_dense(), w[1:].diag())
        torch.testing.assert_close(hg.v2e_update(torch.ones(2, 1)), w[:, None])
        result = hg.v2e_update_of_group("pair", torch.ones(1, 1))
        torch.testing.assert_close(result, w[1:, None])
        expected = torch.tensor([[3 * weight], [3 * weight], [10.0]])
        torch.testing.assert_close(hg.smoothing_with_HGNN(x), expected)
        torch.testing.assert_close(hg.L_HGNN.to_dense() @ x, expected)
        expected[2] = 0
        torch.testing.assert_close(hg.smoothing_with_HGNN_of_group("pair", x), expected)

    check(h, 1.0)
    record = h.e_property["pair"][0]
    record["w_e"] = 3.0
    check(h, 3.0)
    clone = h.clone()
    record.pop("w_e")
    check(h, 1.0)
    h.add_hyperedges([1, 0], e_weight=2, group_name="pair")
    check(h, 3.0)
    check(clone, 3.0)
    clone.e_property["pair"][0].update(w_e=4.0)
    check(clone, 4.0)
    assert clone.e[2][1] == {"color": "blue"}


def test_hypergcn_fast_normalization_and_graph_edits(monkeypatch):
    from easygraph import Hypergraph
    from easygraph.model.hypergraphs.hypergcn import HyperGCN

    h = Hypergraph(2, e_list=[[0, 1]])
    x = torch.tensor([[2.0], [5.0]])
    model = HyperGCN(1, 1, 1).eval()
    monkeypatch.setattr(torch, "rand", torch.ones)
    with torch.no_grad():
        for layer in model.layers:
            layer.theta.weight.fill_(1)
            layer.theta.bias.zero_()
    a = torch.tensor([[1.0, 0.5], [0.5, 1.0]])
    p = a / 1.5
    torch.testing.assert_close(model(x, h), p @ p @ x)
    g = model.cached_g
    assert g.number_of_edges() == 1
    torch.testing.assert_close(g.A.to_dense(), a)
    torch.testing.assert_close(g.L_GCN.to_dense(), p)
    copied = g.copy()
    g[0][1]["label"] = "edge"
    torch.testing.assert_close(g.A.to_dense(), a)
    torch.testing.assert_close(copied.A.to_dense(), a)
    g[1][0]["weight"] = 1.0
    torch.testing.assert_close(model(x, h), x.mean().expand_as(x))
    torch.testing.assert_close(copied.L_GCN.to_dense(), p)


def test_hypergcn_mediators_and_isolates(monkeypatch):
    monkeypatch.setattr(torch, "rand", torch.ones)
    x = torch.tensor([[3.0], [8.0], [1.0], [4.0]], dtype=torch.float64)
    h = eg.Hypergraph(4)

    def project():
        return eg.Hypergraph.from_hypergraph_hypergcn(h, x, with_mediator=True)

    torch.testing.assert_close(project().A.to_dense(), torch.eye(4))
    h.add_hyperedges([[], [0], [1, 2]])
    assert project().edges == [(1, 2, {"weight": 1.0})]
    kept = eg.Hypergraph.from_hypergraph_hypergcn(h, x, remove_selfloop=False)
    assert kept[0][0]["weight"] == 1 and kept.A.to_dense()[0, 0] == 2
    h.clear()
    h.add_hyperedges([0, 1, 2])
    triangle = project()
    assert triangle.number_of_edges() == 3
    assert all(d["weight"] == pytest.approx(1 / 3) for u, v, d in triangle.edges)
    assert list(triangle.neighbors(3)) == []
    h.clear()
    h.add_hyperedges([0, 1, 2, 3])
    h.add_hyperedges([1, 2], group_name="other")
    g = project()
    assert g.number_of_edges() == 5 and not g.has_edge(0, 3)
    assert g[1][2]["weight"] == pytest.approx(1.2)


def test_hwnn_unit_wavelet_preserves_input():
    h = eg.Hypergraph(2, e_list=[[0, 1]])
    x = torch.ones(2, 1)
    y = h.smoothing_with_HWNN_wavelet(x, torch.ones(2), torch.ones(1, 1))
    torch.testing.assert_close(y, x)


@pytest.mark.parametrize("approx", [False, True])
def test_hwnn_integer_features_keep_fractional_weights_and_gradients(approx):
    h = eg.Hypergraph(1, e_list=[[0]])
    conv = eg.HWNNConv(1, 1, 1, approx=approx)
    with torch.no_grad():
        conv.W.fill_(0.5)
        conv.W_d.fill_(1)
        conv.par.copy_(torch.tensor([1.0, 0.0, 1.0, 0.0]))
    y = conv(torch.tensor([[2]]), h)
    torch.testing.assert_close(y, torch.ones(1, 1))
    dw, dd = torch.autograd.grad(y.sum(), (conv.W, conv.W_d))
    torch.testing.assert_close(dw, torch.tensor([[2.0]]))
    torch.testing.assert_close(dd, torch.ones(1))


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def hwnn_device(request):
    if request.param == "cpu":
        yield torch.device("cpu")
        return
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")
    with torch.cuda.device(0):
        yield torch.device("cuda", 1 if torch.cuda.device_count() > 1 else 0)


def test_hwnn_double_weight_cancellation(hwnn_device):
    h = eg.Hypergraph(1, e_list=[[0]], e_weight=1 + 2**-25, device=hwnn_device)
    x = torch.full((1, 1), 2**25, dtype=torch.float64, device=hwnn_device)
    # A previous float32 pass rounds the weight to one.
    torch.testing.assert_close(h.smoothing_with_HGNN(x.float()), x.float())
    par = x.new_tensor([1, -1, 1, 0])
    y = h.smoothing_with_HWNN_approx(x, par, x.new_ones(1), 2, 2, x.new_ones(1, 1))
    torch.testing.assert_close(y, -torch.ones_like(x))
    torch.testing.assert_close(h.v2e(x) - x, torch.ones_like(x))


def test_hwnn_approx_large_hyperedge_and_isolate():
    n = 50001
    h = eg.Hypergraph(n, e_list=[list(range(n - 1))])
    x = torch.ones(n, 1)
    y = h.smoothing_with_HWNN_approx(
        x, torch.ones(6), torch.ones(n), 3, 3, torch.ones(1, 1)
    )
    # Each I + Theta + Theta^2 triples the constant signal on the edge only.
    torch.testing.assert_close(y[:-1], 9 * x[:-1])
    torch.testing.assert_close(y[-1], x[-1])


@pytest.mark.parametrize("approx", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_hwnn_convolution_against_dense_operators(approx, dtype, hwnn_device):
    h = eg.Hypergraph(3, e_list=[[0, 1], [1]], e_weight=[1.5, 0.2], device=hwnn_device)
    x = torch.tensor(
        [[2, 1], [-1, 3], [3, 0]], dtype=dtype, device=hwnn_device, requires_grad=True
    )
    conv = eg.HWNNConv(2, 1, 3, K1=3, K2=2, approx=approx).to(hwnn_device, dtype)
    with torch.no_grad():
        conv.W.copy_(x.new_tensor([[2], [-0.5]]))
        conv.W_d.copy_(x.new_tensor([1, 2, 3]))
        conv.par.copy_(x.new_tensor([1, 2, -0.25, -0.5, 0.25]))
    i = torch.eye(3, dtype=dtype, device=hwnn_device)
    # The pair contributes 1.5 / 2. Vertex 1 has degree two, vertex 2 is isolated.
    off = 0.75 / math.sqrt(2)
    theta = x.new_tensor([[0.75, off, 0], [off, 0.475, 0], [0, 0, 0]])
    inputs = (x, conv.W, conv.W_d)
    if approx:
        a, b, c, d, e = conv.par
        left, right = a * i + b * theta + c * (theta @ theta), d * i + e * theta.T
        inputs += (conv.par,)
    else:
        left, right = torch.matrix_exp(theta - i), torch.matrix_exp(i - theta)
    expected = left @ conv.W_d.diag() @ right @ x @ conv.W
    actual = conv(x, h)
    tol = dict(atol=1e-12, rtol=1e-11) if dtype == torch.float64 else {}
    torch.testing.assert_close(actual, expected, **tol)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), inputs),
        torch.autograd.grad(expected.sum(), inputs),
        **tol,
    )
