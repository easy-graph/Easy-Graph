def require_cpp():
    from importlib.util import find_spec

    # An unbuilt checkout exposes cpp_easygraph as a namespace package.
    spec = find_spec("cpp_easygraph")
    if spec is None or spec.origin is None:
        import pytest

        pytest.skip("Requires the compiled cpp_easygraph extension")

    import cpp_easygraph

    return cpp_easygraph
