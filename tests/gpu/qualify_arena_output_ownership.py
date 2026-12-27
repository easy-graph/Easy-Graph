"""Owner-only GPU semantics with live ownership checks on the public CSR fixture.

The owner must hold the shared GPU lock and apply the recorded resource gate.
This file is import-safe and never executes GPU work without --execute-gpu.
"""
import hashlib
import json

from pathlib import Path


def run(device, *, expected_package=None):
    import numpy as np
    import qualify_public_csr

    from qualify_capability_route import checked_package

    package = checked_package(expected_package, __file__, qualify_public_csr.__file__)
    from easygraph.gpu._bridge import _Bridge

    original = _Bridge._own_result
    held, observations = [], []

    def observe(
        self, graph_id, algorithm, values, begin, metrics, parameters, **kwargs
    ):
        result = original(
            self, graph_id, algorithm, values, begin, metrics, parameters, **kwargs
        )
        if algorithm == "wcc":
            ownership = result.backend_metrics["wcc_public_output"]
            if (
                ownership["ownership"] != "adopt_certified_arena_download"
                or ownership["canonical_output_write_bytes"] != 0
                or ownership["canonical_copy_bytes_avoided"] != result.values.nbytes
            ):
                raise AssertionError("WCC did not adopt the certified download")
        else:
            key = "pr" if algorithm == "weighted_pr" else algorithm
            ownership = result.backend_metrics[key + "_public_output_ownership"]
            if ownership["route"] != "adopt_arena_download":
                raise AssertionError(f"{algorithm} used {ownership['route']}")
        if (
            result.values is not values
            or ownership["bridge_copy_bytes"] != 0
            or ownership["bridge_copy_bytes_avoided"] != result.values.nbytes
        ):
            raise AssertionError(f"{algorithm} did not transfer the complete buffer")
        if (
            result.values.dtype != np.float64
            or not result.values.flags.owndata
            or result.values.flags.writeable
        ):
            raise AssertionError(f"{algorithm} returned an invalid public array")
        held.append((values, values.view(np.uint64).copy()))
        observations.append(
            dict(
                algorithm=algorithm,
                values=len(result.values),
                ownership=ownership,
                output_sha256=hashlib.sha256(result.values.tobytes()).hexdigest(),
            )
        )
        return result

    _Bridge._own_result = observe
    try:
        reference = qualify_public_csr.run(
            device, expected_package=package, _bridge_outputs=held
        )
    finally:
        _Bridge._own_result = original
    if len(held) != 33 or [o["algorithm"] for o in observations] != [
        c["algorithm"] for c in reference["checks"]
    ]:
        raise AssertionError("Expected one ownership observation per CSR check")
    for values, bits in held:
        np.testing.assert_array_equal(values.view(np.uint64), bits)
        if values.flags.writeable:
            raise AssertionError("Arena output became writable after close")
    files = [
        "easygraph/gpu/_arena_output.py",
        "easygraph/gpu/_arena/gpu_runtime.py",
        "easygraph/gpu/_bridge.py",
        "easygraph/gpu/_core.py",
        "easygraph/gpu/session.py",
        "easygraph/gpu/_arena/trace_backends.py",
        "tests/gpu/qualify_public_csr.py",
        "tests/gpu/qualify_capability_route.py",
    ]
    files.extend(
        name for name in reference["source_bindings"] if name.startswith("native/")
    )
    bindings = {name: reference["source_bindings"][name] for name in files}
    bindings["tests/gpu/qualify_arena_output_ownership.py"] = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    return dict(
        status="PASS_GPU_ARENA_OUTPUT_OWNERSHIP",
        performance_eligible=False,
        gpu_device=device,
        values_bitwise_unchanged_after_updates_queries_close=True,
        checks=observations,
        complete_semantic_qualification=reference,
        source_bindings=bindings,
    )


def main():
    from qualify_capability_route import qualify

    result = qualify(run, __doc__)
    print(json.dumps({"status": result["status"], "checks": len(result["checks"])}))


if __name__ == "__main__":
    main()
