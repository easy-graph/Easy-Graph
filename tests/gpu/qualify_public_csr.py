"""Explicit GPU semantic qualification of the independent CSR candidate.

The experiment owner supplies the global GPU lock/resource gate. Importing this
file executes no GPU work. This is not a performance measurement.
"""
import json


def run(device, *, expected_package=None, _bridge_outputs=None):
    import numpy as np

    from qualify_capability_route import bind_native
    from qualify_capability_route import check_query
    from qualify_capability_route import checked_package
    from qualify_capability_route import references
    from qualify_capability_route import source_bindings

    package = checked_package(expected_package, __file__)
    from easygraph.gpu import Session
    from easygraph.gpu import StaleRequestError

    nodes = np.array([-9, 4, 10, 11, 13, 99], dtype=np.int64)
    edges = np.array([[-9, 4], [4, 10], [10, -9], [10, 11], [13, 99]], dtype=np.int64)
    weights = np.array([1.25, 2.5, 4.75, 0.0, 3.125], dtype=np.float64)
    payload = dict(
        nodes=nodes.copy(),
        offsets=np.array([0, 1, 2, 4, 4, 5, 5], np.int32),
        indices=np.array([1, 2, 0, 3, 5], np.int32),
        weights=weights.copy(),
    )
    outputs, checks, bindings = [], [], {}
    with Session.create(
        {"g": payload},
        devices=(device,),
        state_model="journal",
        algorithms=("bfs", "sssp", "wcc", "pr", "weighted_pr"),
        input_format="csr",
        budget_bytes=256 << 20,
        pr_tolerance_l1=1e-11,
        pr_max_iter=2000,
    ) as session:
        plan = session.dispatch_plan
        if plan.backend != "arena" or plan.input_kind != "owned_csr":
            raise AssertionError("Expected the owned CSR arena route")
        owned = session._backend.backend.session.journal._records["g"].base_edges
        if owned._expanded_pairs is not None:
            raise AssertionError("CSR admission expanded endpoint pairs")
        profile = dict(session._backend.producer_profiles["g"])
        if profile["dense_endpoint_temporary_bytes"] != 0 or profile[
            "canonical_dense_endpoint_bytes_avoided"
        ] != 16 * len(edges):
            raise AssertionError("Unexpected CSR endpoint allocation")
        # Caller mutations must not alter the registered snapshot or source map.
        payload["nodes"][:] = 777
        payload["offsets"][:] = 0
        payload["indices"][:] = 0
        payload["weights"][:] = 99

        def check_all(stage, source):
            for algorithm, expected in references(
                nodes, edges, weights, source
            ).items():
                check = check_query(
                    session,
                    nodes,
                    source,
                    algorithm,
                    expected,
                    outputs,
                    _bridge_outputs,
                )
                checks.append(dict(check, stage=stage))

        check_all("initial_after_caller_mutation", -9)
        check_all("repeat", -9)
        stale = session.request("g", "sssp", {"source": 10})
        session.update("g", {"set": np.array([[-9.0, 4.0, 5.5], [10.0, 11.0, 2.0]])})
        weights[[0, 3]] = 5.5, 2.0
        try:
            session.execute(stale)
        except StaleRequestError:
            pass
        else:
            raise AssertionError("CSR pre-update request did not become stale")
        check_all("weight_set", 10)
        session.update("g", {"insert": np.array([[99.0, -9.0, 2.0]])})
        edges = np.vstack([edges, [99, -9]])
        weights = np.r_[weights, 2.0]
        check_all("arc_insert", 99)
        session.update("g", {"delete": np.array([[10, 11]], dtype=np.int64)})
        keep = ~((edges[:, 0] == 10) & (edges[:, 1] == 11))
        edges, weights = edges[keep], weights[keep]
        check_all("arc_delete", 10)
        bind_native(package, session, bindings)
    # Reciprocal CSR and a zero-arc graph retain all explicit isolated nodes.
    for zero_arcs in (False, True):
        labels = np.arange(4, dtype=np.int64)
        arcs = (
            np.empty((0, 2), np.int64)
            if zero_arcs
            else np.array([[0, 1], [1, 0]], np.int64)
        )
        row = (
            np.zeros(5, np.int32) if zero_arcs else np.array([0, 1, 2, 2, 2], np.int32)
        )
        col = np.empty(0, np.int32) if zero_arcs else np.array([1, 0], np.int32)
        source = 3 if zero_arcs else 0
        expected_now = references(labels, arcs, np.ones(len(arcs)), source)
        with Session.create(
            {"g": dict(nodes=labels.copy(), offsets=row, indices=col)},
            devices=(device,),
            input_format="csr",
            budget_bytes=256 << 20,
            pr_tolerance_l1=1e-11,
            pr_max_iter=2000,
        ) as session:
            for algorithm in ("bfs", "sssp", "wcc", "pr"):
                check = check_query(
                    session,
                    labels,
                    source,
                    algorithm,
                    expected_now[algorithm],
                    outputs,
                    _bridge_outputs,
                )
                checks.append(
                    dict(
                        check,
                        stage="zero_arc" if zero_arcs else "reciprocal",
                        explicit_isolates=2 if len(arcs) else 4,
                    )
                )
            bind_native(package, session, bindings)
    if len(checks) != 33:
        raise AssertionError("Expected 33 CSR checks")
    for output, saved in outputs:
        np.testing.assert_array_equal(output.values, saved)
        if output.values.flags.writeable:
            raise AssertionError("CSR output became writable after close")
    return dict(
        status="PASS_GPU_CSR_SEMANTICS",
        performance_eligible=False,
        gpu_device=device,
        checks=checks,
        initial_profile=profile,
        caller_arrays_independent=True,
        old_outputs_survive_updates_and_close=True,
        source_bindings={**source_bindings(package, __file__), **bindings},
        throughput_claim=False,
    )


def main():
    from qualify_capability_route import qualify

    result = qualify(run, __doc__)
    print(json.dumps({"status": result["status"], "performance_eligible": False}))


if __name__ == "__main__":
    main()
