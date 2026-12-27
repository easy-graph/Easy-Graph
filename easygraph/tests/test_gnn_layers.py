from unittest.mock import patch

import pytest

import easygraph as eg


torch = pytest.importorskip("torch")


def test_unigin_bias_and_gradients():
    layer = eg.UniGINConv(1, 1, eps=1, train_eps=True, is_last=True)
    with torch.no_grad():
        layer.theta.weight.fill_(2)
        layer.theta.bias.fill_(1)
    x = torch.zeros(2, 1, requires_grad=True)
    out = layer(x, eg.Hypergraph(2, e_list=[[0, 1]]))
    torch.testing.assert_close(out, torch.ones_like(x))
    out[0].backward()
    assert layer.eps.grad.item() == 0
    assert layer.theta.bias.grad.item() == 1
    torch.testing.assert_close(x.grad, torch.tensor([[5.0], [1.0]]))


def _setgnn(num_classes=1, **kwargs):
    pytest.importorskip("torch_geometric")
    return eg.SetGNN(
        1,
        num_classes,
        All_num_layers=1,
        MLP_num_layers=1,
        Classifier_num_layers=1,
        **kwargs,
    ).eval()


def _linear_model(aggregate="sum", **kwargs):
    model = _setgnn(
        MLP_hidden=1, normalization="None", aggregate=aggregate, PMA=False, **kwargs
    )
    with torch.no_grad():
        for layer in model.modules():
            if isinstance(layer, torch.nn.Linear):
                layer.weight.fill_(1)
                layer.bias.zero_()
    return model


def test_setgnn_mean_and_gradients():
    model = _linear_model(aggregate="mean", self_loop=False)
    x = torch.tensor([[1.0], [3.0], [7.0], [11.0]], requires_grad=True)
    out = model({"features": x, "edge_list": [[0, 1], [1, 2]]})
    # The two edges have means 2 and 5. Vertex 1 belongs to both.
    torch.testing.assert_close(out, x.new_tensor([[2], [3.5], [5], [0]]))
    out.sum().backward()
    torch.testing.assert_close(x.grad, x.new_tensor([[0.75], [1.5], [0.75], [0]]))


def test_setgnn_incidence_order_and_added_loops():
    model = _linear_model(LearnMask=True, norm=torch.ones(2))
    x = torch.tensor([[1.0], [3.0]])
    data = {"features": x, "edge_list": [[1], [0]], "weight": [2, 3]}
    out = model(data)
    torch.testing.assert_close(out, x.new_tensor([[9], [12]]))
    out.sum().backward()
    torch.testing.assert_close(model.Importance.grad, x.new_tensor([24, 18]))

    data["edge_list"] = [[0, 1]]
    torch.testing.assert_close(model(data), x.new_tensor([[23], [36]]))
    data["weight"] = [2, 3, 4, 5]
    torch.testing.assert_close(model(data), x.new_tensor([[38], [108]]))
    data["weight"] = [2, 3, 4]
    with pytest.raises(ValueError, match="incidence"):
        model(data)


def test_setgnn_isolates_receive_decoder_bias():
    model = _linear_model(self_loop=False)
    bias = model.E2VConvs[0].f_dec.lins[0].bias
    with torch.no_grad():
        bias.fill_(1)
    x = torch.tensor([[1.0], [3.0], [5.0], [7.0]])
    out = model({"features": x, "edge_list": [[0, 2]]})
    torch.testing.assert_close(out, x.new_tensor([[7], [1], [7], [1]]))
    perm = [0, 3, 2, 1]
    swapped = model({"features": x[perm], "edge_list": [[0, 2]]})
    torch.testing.assert_close(swapped, out[perm])
    out.sum().backward()
    assert bias.grad.item() == 4


def test_setgnn_attention_weights_and_mask():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        model = _setgnn(
            2,
            MLP_hidden=8,
            heads=2,
            LearnMask=True,
            norm=torch.ones(2),
            self_loop=False,
        )
    x = torch.tensor([[1.0], [3.0], [5.0], [7.0]])
    data = {"features": x, "edge_list": [[0, 2]]}
    unweighted = model(data)
    # Muting vertex 0 blocks its incoming message and changes the edge seen by 2.
    muted = model(dict(data, weight=[0, 1]))
    torch.testing.assert_close(muted[0], muted[1])
    assert not torch.allclose(muted[2], unweighted[2])
    weight = torch.tensor([2.0, 3.0], requires_grad=True)
    out = model(dict(data, weight=weight))
    torch.testing.assert_close(out[1], out[3])
    out[0, 0].backward()
    grad = model.Importance.grad
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    torch.testing.assert_close(grad, weight.grad * weight)


def test_setgnn_base_data_optional_weight():
    from easygraph.datasets.hypergraph.hypergraph_dataset_base import BaseData

    model = _linear_model(self_loop=False)
    x = torch.tensor([[1.0], [3.0]])
    data = BaseData("local")
    data._content.update(features=x, edge_list=[[0, 1]], num_vertices=2)
    torch.testing.assert_close(model(data), model(dict(data._content)))
    data._content["weight"] = [2, 3]
    torch.testing.assert_close(model(data), x.new_tensor([[22], [33]]))


def test_setgnn_tensor_membership_edits():
    model = _linear_model(self_loop=False)
    x = torch.tensor([[1.0], [3.0], [5.0]])
    edges = torch.tensor([[0, 1]])
    data = {"features": x, "edge_list": edges}
    torch.testing.assert_close(model(data), x.new_tensor([[4], [4], [0]]))
    data["features"] = 2 * x
    with patch.object(torch.Tensor, "tolist", side_effect=AssertionError):
        warm = model(data)
    torch.testing.assert_close(warm, x.new_tensor([[8], [8], [0]]))
    edges[0, 1] = 2
    torch.testing.assert_close(model(data), x.new_tensor([[12], [0], [12]]))
