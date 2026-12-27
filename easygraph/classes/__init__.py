"""Basic graph types are independent of the optional tensor runtime."""

from .directed_graph import DiGraph
from .directed_multigraph import MultiDiGraph
from .graph import Graph
from .graphviews import *
from .multigraph import MultiGraph
from .operation import *


def __getattr__(name):
    if name in ("GraphC", "DiGraphC", "__all__"):
        from ._native_graphs import DiGraphC
        from ._native_graphs import GraphC

        globals().update(GraphC=GraphC, DiGraphC=DiGraphC)
    if name in ("EGGPUBulkGraph", "read_eggpu_csr", "__all__"):
        from .eggpu_bulk_graph import EGGPUBulkGraph
        from .eggpu_bulk_graph import read_eggpu_csr

        globals().update(EGGPUBulkGraph=EGGPUBulkGraph, read_eggpu_csr=read_eggpu_csr)
    if name in ("Hypergraph", "BaseHypergraph", "load_structure", "__all__"):
        from easygraph._optional import HAS_TORCH
        from easygraph._optional import optional_torch_modules

        if HAS_TORCH:
            with optional_torch_modules():
                from .base import BaseHypergraph
                from .base import load_structure

                globals().update(
                    BaseHypergraph=BaseHypergraph, load_structure=load_structure
                )
                from .hypergraph import Hypergraph

                globals()["Hypergraph"] = Hypergraph
        if name == "__all__":
            return [key for key in globals() if not key.startswith("_")]
    if name in globals():
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__getattr__("__all__")))
