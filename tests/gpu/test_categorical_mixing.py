"""Shared CPU metrics and input boundaries in the two distributions."""

import numpy as np
import pytest

import easygraph as eg


def test_local_assortment_matches_edge_probabilities():
    # Each node contributes its weighted chance of traversing a same-type edge.
    edges = [(0, 1), (1, 2), (2, 3)]
    alphas = [0.0, 0.4, 0.95]
    scores, overall, confidence = eg.localAssort(edges, [10, 10, 70, 70], pr=alphas)
    transition = np.array(
        [[0, 1, 0, 0], [0.5, 0, 0.5, 0], [0, 0.5, 0, 0.5], [0, 0, 1, 0]]
    )
    # Both classes account for three stubs. The expected agreement is 1/2.
    for column, alpha in enumerate(alphas):
        visits = (1 - alpha) * np.linalg.inv(np.eye(4) - alpha * transition)
        np.testing.assert_allclose(scores[:, column], visits @ [1, 0, 0, 1], atol=1e-5)
    ref = eg.localAssort(edges, np.array([0, 0, 1, 1]), pr=alphas)
    np.testing.assert_allclose(overall, ref[1])
    np.testing.assert_allclose(confidence, 1)


def test_missing_category_mass_is_normalized_per_scale():
    # At node 1 only half the outgoing mass has known categories.
    edges = [(0, 1), (1, 2), (2, 3), (3, 4)]
    with np.errstate(all="raise"):
        scores, total, confidence = eg.localAssort(
            edges, ["a", "a", None, "b", "b", "c"], pr=[0, 0.5], missingValue=None
        )
    assert np.isnan(scores[2, 0]) and np.isnan(total[5])
    assert confidence[5] == 0 and 0 < confidence[1] < 1
    np.testing.assert_allclose(scores[[0, 1, 3, 4]], 1)
    np.testing.assert_allclose(total[:5], 1)


@pytest.mark.parametrize("labels", [[2, 2], [-1, -1], [2, -1]])
def test_undefined_mixing_reports_nan_without_invalid_division(labels):
    with np.errstate(all="raise"):
        scores, total, mass = eg.localAssort([(0, 1)], labels, pr=[0, 0.5])
    assert np.isnan(scores).all() and np.isnan(total).all()
    np.testing.assert_allclose(mass, int(labels == [2, 2]))


def test_mixing_empty_directed_and_zero_walk_probability():
    with np.errstate(all="raise"):
        scores, total, mass = eg.localAssort([], [], pr=[0])
        assert scores is None and total.shape == mass.shape == (0,)
        scores, total, mass = eg.localAssort(
            [(0, 1), (1, 2)], [1, 2, 1], pr=[0], undir=False
        )
    assert scores is None and np.isfinite(total[:2]).all()
    assert np.isnan(total[2]) and mass[2] == 0


@pytest.mark.parametrize("pr", [[], [np.nan], [1.2], [-0.1], [[0.5]]])
def test_bad_walk_probability(pr):
    with pytest.raises(ValueError, match="probability"):
        eg.localAssort([(0, 1)], [0, 1], pr=pr)


def test_missing_attribute_row_names_the_input():
    with pytest.raises(ValueError, match="node_attr"):
        eg.localAssort([(0, 2)], [1, 2])


def test_periodic_directed_walk_and_integral_are_stable():
    # A directed 3-cycle never settles under undamped power iteration.
    edges = [(0, 1), (1, 2), (2, 0)]
    scores, total, confidence = eg.localAssort(edges, [0, 0, 1], pr=[0, 1], undir=False)
    np.testing.assert_allclose(scores[:, 0], [1, -1.25, -1.25])
    np.testing.assert_allclose(scores[:, 1], -0.5, atol=1e-12)
    # The same-type edge starts at 0. Its walk mass from 0 integrates
    # 1/(1+a+a**2) between 0 and 1.
    integral = np.pi / (3 * np.sqrt(3))
    assert total[0] == pytest.approx((integral - 5 / 9) / (4 / 9), abs=1e-11)
    np.testing.assert_allclose(confidence, 1)


def test_incomplete_edge_names_both_endpoints():
    with pytest.raises(ValueError, match="source and a target"):
        eg.localAssort([(0,)], [0])


def test_graphml_empty_yfiles_shape_retains_type():
    data = """<graphml xmlns="http://graphml.graphdrawing.org/xmlns"
        xmlns:y="http://www.yworks.com/xml/graphml">
        <key for="node" id="s" yfiles.type="nodegraphics"/>
        <graph edgedefault="directed">
          <node id="v"><data key="s"><y:GenericNode configuration="start"/></data></node>
        </graph>
        </graphml>"""
    assert eg.parse_graphml(data).nodes["v"]["shape_type"] == "start"
