from math import sqrt
from unittest.mock import patch

import numpy as np
import pytest

import easygraph as eg


torch = pytest.importorskip("torch")


def _empty_task(work, name, overwrite=True):
    return eg.HypergraphVertexClassificationTask(
        work, {}, None, None, None, "cpu", study_name=name, overwrite=overwrite
    )


def test_study_links(tmp_path):
    work = tmp_path / "studies"
    other = tmp_path / "other"
    other.mkdir()
    work.mkdir()
    (work / "link").symlink_to(other, target_is_directory=True)
    (work / "broken").symlink_to(work / "absent", target_is_directory=True)
    study = work / "named"
    study.mkdir()
    (study / "cache").symlink_to(other, target_is_directory=True)
    for name in ("link", "broken", "named"):
        for overwrite in (False, True):
            with pytest.raises(ValueError):
                _empty_task(work, name, overwrite)
    assert not any(other.iterdir())


def test_missing_work_root_component(tmp_path):
    keep = _empty_task(tmp_path, "keep")
    saved = keep.log_file.read_bytes()
    with pytest.raises(ValueError):
        _empty_task(tmp_path / "missing" / "..", "keep")
    assert keep.log_file.read_bytes() == saved
    assert list(keep.cache_root.parent.iterdir()) == [keep.cache_root]


def test_study_directories(tmp_path):
    for name in ("", ".", "..", "a/b", "../other", r"..\other", str(tmp_path)):
        with pytest.raises(ValueError):
            _empty_task(tmp_path, name)

    study = tmp_path / "named"
    study.mkdir()
    old = study / "train.csv"
    old.write_bytes(b"original")
    with pytest.raises(ValueError):
        _empty_task(tmp_path, "named")
    assert old.read_bytes() == b"original"
    (study / "cache").mkdir()
    log = study / "log.txt"
    log.write_bytes(b"user log")
    with pytest.raises(ValueError):
        _empty_task(tmp_path, "named")
    assert log.read_bytes() == b"user log"
    log.unlink()
    previous = study / "cache" / "0_model.pth"
    previous.write_bytes(b"previous")
    reused = _empty_task(tmp_path, "named", overwrite=False)
    assert reused.cache_root != previous.parent
    assert _empty_task(tmp_path, "named").study_root == study
    assert old.read_bytes() == b"original" and previous.read_bytes() == b"previous"
    with patch("time.strftime", return_value="same-second"):
        first = _empty_task(tmp_path, None)
        saved = first.log_file.read_bytes()
        assert _empty_task(tmp_path, None).study_root != first.study_root
        assert first.log_file.read_bytes() == saved


def _classification_task(work, model_builder, **options):
    def train_config(trial, model):
        return {
            "optimizer": torch.optim.SGD(model.parameters(), lr=0),
            "criterion": torch.nn.CrossEntropyLoss(),
        }

    data = {
        "features": torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
        "structure": eg.Hypergraph(3, e_list=[[0, 1, 2]]),
        "labels": torch.tensor([0, 0, 1]),
        "train_mask": torch.tensor([1, 2]),
        "val_mask": torch.tensor([0]),
        "test_mask": torch.tensor([0]),
    }
    evaluator = eg.build_evaluator("hypergraph_vertex_classification", ["accuracy"])
    return eg.HypergraphVertexClassificationTask(
        work, data, model_builder, train_config, evaluator, "cpu", **options
    )


def test_independent_study_runs(tmp_path):
    def task(overwrite=False):
        return _classification_task(
            tmp_path,
            lambda trial: eg.HGNN(2, 2, 2),
            study_name="same",
            overwrite=overwrite,
        )

    first, second = task(), task()
    first.run(1)
    original = first.cache_root
    saved = {path: path.read_bytes() for path in original.iterdir()}
    assert {p.name for p in saved} == {"0_model.pth", "0_structure.dhg"}
    second.data["structure"] = eg.Hypergraph(3, e_list=[[0, 1]])
    second.run(1)
    assert second.best_structure.e == second.data["structure"].e
    first.run(1)
    assert len({original, first.cache_root, second.cache_root}) == 3
    assert all(path.read_bytes() == content for path, content in saved.items())

    user_file = first.study_root / "notes"
    user_file.write_text("keep")
    replacement = task(overwrite=True)
    replacement.run(1)
    assert replacement.study_root == first.study_root
    assert user_file.read_text() == "keep"
    assert replacement.log_file.read_text().count("Best trial:") == 1


def test_move_after_training(tmp_path):
    task = _classification_task(tmp_path, lambda trial: eg.HGNN(2, 2, 2))
    task.run(1)
    target = torch.device("cpu:0")
    task.to(target)
    assert task.best_structure.device == target
    assert task.test()["accuracy"] == task.best_trial.value


def test_hypergcn_restores_best_projection(tmp_path):
    def build_model(trial):
        model = eg.HyperGCN(2, 2, 2, fast=True, drop_rate=0)
        for layer in model.layers:
            torch.nn.init.eye_(layer.theta.weight)
            torch.nn.init.zeros_(layer.theta.bias)
        return model

    task = _classification_task(tmp_path, build_model)
    # Opposite extrema connect vertex 0 to different classes.
    first = torch.tensor([[0.8], [0.2]])
    second = first.flip(0)
    with patch.object(torch, "rand", side_effect=[first, second, second]):
        task.run(1, num_trials=2)
        assert [trial.value for trial in task.study.trials] == [1, 0]
        assert task.test()["accuracy"] == task.best_trial.value


@pytest.mark.parametrize(
    "direction,epochs,score",
    [("maximize", 1, 0), ("minimize", 2, 0), ("maximize", 2, 1)],
)
def test_training_restores_best_epoch(tmp_path, direction, epochs, score):
    from optuna.samplers import TPESampler

    def build_model(trial):
        model = eg.HGNNConv(1, 2, bias=False, is_last=True)
        with torch.no_grad():
            model.theta.weight.copy_(torch.tensor([[0.0], [-2.0]]))
        return model

    def train_config(trial, model):
        return {
            "optimizer": torch.optim.SGD(model.parameters(), lr=1),
            "criterion": torch.nn.CrossEntropyLoss(),
        }

    data = {
        "features": torch.tensor([[1.0], [1.0], [-1.0]]),
        "structure": eg.Hypergraph(3, e_list=[[0, 1], [2]]),
        "labels": torch.tensor([1, 1, 0]),
        "train_mask": torch.tensor([0]),
        "val_mask": torch.tensor([1]),
        "test_mask": torch.tensor([1, 2]),
    }
    evaluator = eg.build_evaluator("hypergraph_vertex_classification", ["accuracy"])
    task = eg.HypergraphVertexClassificationTask(
        tmp_path, data, build_model, train_config, evaluator, "cpu"
    )
    marker = task.cache_root / "keep"
    marker.touch()
    with torch.random.fork_rng(devices=[]), patch(
        "easygraph.experiments.base.TPESampler", wraps=TPESampler
    ) as sampler:
        torch.random.default_generator.manual_seed(2**32 + 13)
        task.run(epochs, num_trials=2, direction=direction)
    sampler.assert_called_once_with(seed=13)
    assert "Random seed is 13" in task.log_file.read_text()
    assert task.best_trial.value == task.test()["accuracy"] == score
    assert task.best_model.theta.weight[0].item() < 0
    assert task.best_structure.e == data["structure"].e
    assert {p.name for p in task.cache_root.iterdir()} == {
        "keep",
        "0_model.pth",
        "0_structure.dhg",
    }


def test_training_with_confusion_matrix(tmp_path):
    pytest.importorskip("sklearn.metrics")
    task = _classification_task(tmp_path, lambda trial: eg.HGNN(2, 2, 2))
    task.evaluator = eg.build_evaluator(
        "hypergraph_vertex_classification", ["accuracy", "confusion_matrix"]
    )
    task.data["test_mask"] = torch.arange(3)
    task.run(1)
    matrix = task.test()["confusion_matrix"]
    assert matrix.sum() == 3 and str(matrix) in task.log_file.read_text()


@pytest.mark.parametrize(
    "extra,index,score",
    [
        (None, 0, 0.5),
        ({"f1_score": {"average": "macro"}}, 1, 7 / 18),
        ("confusion_matrix", 0, 0.5),
    ],
)
def test_classification_batches(extra, index, score):
    metrics = ["accuracy"]
    if extra is not None:
        pytest.importorskip("sklearn.metrics")
        metrics.append(extra)
    evaluator = eg.build_evaluator(
        "hypergraph_vertex_classification", metrics, validate_index=index
    )
    y = torch.tensor([0, 0, 1, 2])
    pred = torch.tensor([0, 1, 1, 1])
    expected = evaluator.test(y, pred)
    for labels, guesses in [(y[:3], torch.eye(3)[pred[:3]]), (y[3:], pred[3:])]:
        evaluator.validate_add_batch(labels, guesses)
        evaluator.test_add_batch(labels, guesses)
    pred.zero_()
    assert evaluator.validate_epoch_res() == pytest.approx(score)
    actual = evaluator.test_epoch_res()
    assert actual["accuracy"] == 0.5
    for key in expected:
        np.testing.assert_equal(actual[key], expected[key])
    assert evaluator.test_epoch_res() is actual
    evaluator.test_add_batch(y, y)
    evaluator.validate_add_batch(y, y)
    assert evaluator.validate_epoch_res() == evaluator.test_epoch_res()["accuracy"] == 1
    assert actual["accuracy"] == 0.5


def _unit_layer(layer):
    with torch.no_grad():
        layer.theta.weight.fill_(1)
        layer.theta.bias.zero_()
    return layer.eval()


def test_unigcn_degrees(device="cpu"):
    conv = _unit_layer(eg.UniGCNConv(1, 1, is_last=True)).to(device)
    x = torch.tensor([[1.0], [3.0], [5.0], [7.0]], device=device)
    hg = eg.Hypergraph(2, e_list=[[0, 1]], device=device)
    torch.testing.assert_close(conv(x[:2], hg), x.new_tensor([[2], [2]]))
    hg = eg.Hypergraph(4, e_list=[[0, 1], [1, 2], [2], []], device=device)
    a, b = 2 / sqrt(1.5), 4 / sqrt(2)
    expected = x.new_tensor([[a], [(a + b) / sqrt(2)], [4.5], [0]])
    torch.testing.assert_close(conv(x, hg), expected)


def test_unigin_self_weight():
    conv = _unit_layer(eg.UniGINConv(1, 1, eps=1, train_eps=True, is_last=True))
    x = torch.tensor([[1.0], [3.0]], requires_grad=True)
    out = conv(x, eg.Hypergraph(2, e_list=[[0, 1]]))
    torch.testing.assert_close(out, torch.tensor([[4.0], [8.0]]))
    out[0].backward()
    assert conv.eps.grad.item() == 1
    torch.testing.assert_close(x.grad, torch.tensor([[2.5], [0.5]]))


def test_hypergcn_projections():
    x = torch.tensor([[1.0], [3.0], [5.0]])
    hg = eg.Hypergraph(3)
    models = [eg.HyperGCN(1, 1, 1, fast=fast).eval() for fast in (False, True)]
    for model in models:
        for layer in model.layers:
            _unit_layer(layer)
    for edge in ([0, 1], [1, 2]):
        hg.clear()
        hg.add_hyperedges(edge)
        adj = hg.from_hypergraph_hypergcn(hg, x).A.to_dense()
        scale = adj.sum(1).rsqrt().diag()
        op = scale @ adj @ scale
        torch.testing.assert_close(models[0].layers[0](x, hg), op @ x)
        for model in models:
            torch.testing.assert_close(model(x, hg), op @ op @ x)


def test_hwnn_dropout():
    hg = eg.Hypergraph(2, e_list=[[0, 1]])
    x = torch.eye(2)
    model = eg.HWNN(2, 2, 2, hid_channels=2, drop_rate=1)
    with torch.no_grad():
        model.par.fill_(1)
        for conv in (model.convolution_1, model.convolution_2):
            conv.W.copy_(x)
            conv.W_d.fill_(1)
            conv.par.copy_(x.new_tensor([1, 0, 0, 1, 0, 0]))
    model.eval()
    for _ in range(2):
        torch.testing.assert_close(model(x, [hg]), x.log_softmax(1))
    model.train()
    torch.testing.assert_close(model(x, [hg]), torch.zeros_like(x).log_softmax(1))


def test_model_exports():
    from easygraph.model import HGNN
    from easygraph.model import UniGCN
    from easygraph.nn import BPRLoss
    from easygraph.nn import EmbeddingRegularization

    assert eg.HGNN is HGNN and eg.UniGCN is UniGCN
    assert eg.BPRLoss is BPRLoss
    assert eg.EmbeddingRegularization is EmbeddingRegularization


def test_model_exports_and_setgnn(device="cpu"):
    try:
        from easygraph.model.hypergraphs.setgnn import SetGNN
    except ModuleNotFoundError as exc:
        assert exc.name in {"torch_geometric", "torch_scatter", "torch_sparse"}
        assert not hasattr(eg.model, "SetGNN")
        pytest.skip(f"SetGNN requires {exc.name}")

    assert eg.SetGNN is eg.model.SetGNN is eg.model.hypergraphs.SetGNN is SetGNN
    model = SetGNN(
        1,
        1,
        MLP_hidden=1,
        MLP_num_layers=0,
        All_num_layers=1,
        Classifier_num_layers=1,
        aggregate="sum",
        PMA=False,
        self_loop=False,
    )
    model.to(device).eval()
    with torch.no_grad():
        model.classifier.lins[0].weight.fill_(1)
        model.classifier.lins[0].bias.zero_()
    x = torch.tensor([[1.0], [3.0], [5.0], [7.0]], device=device)
    data = {"features": x, "edge_list": [[0, 1], [1, 2]], "weight": None}
    torch.testing.assert_close(model(data), x.new_tensor([[4], [12], [8], [0]]))
    data["edge_list"][0][1] = 2
    data["weight"] = torch.tensor([2.0, 1.0, 1.0, 0.5], dtype=torch.float64)
    torch.testing.assert_close(model(data), x.new_tensor([[14], [5.5], [9.75], [0]]))
