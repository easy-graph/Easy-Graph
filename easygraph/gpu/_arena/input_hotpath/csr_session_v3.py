"""Linear-time incoming layout for canonical outgoing CSR."""
from types import MappingProxyType

from scipy.sparse import csr_matrix

from easygraph.gpu._arena.input_hotpath.csr_session import CSRInput
from easygraph.gpu._arena.input_hotpath.csr_session import CSRPreparation
from easygraph.gpu._arena.input_hotpath.csr_session import CSRSession
from easygraph.gpu._arena.input_hotpath.csr_session import CSRStore
from easygraph.gpu._arena.retained_node_map import ImmutableNodeDomain
from easygraph.gpu._arena.round2_topology.state import Direction


def _transpose(outgoing, n):
    incoming = csr_matrix(
        (outgoing.ids, outgoing.col, outgoing.row), shape=(n, n), copy=False
    ).tocsc()
    return Direction(incoming.indptr, incoming.indices, incoming.data)


class LinearCSRStore(CSRStore):
    @staticmethod
    def _domain(labels):
        domain = ImmutableNodeDomain.__new__(ImmutableNodeDomain)
        mapping = {v: i for i, v in enumerate(labels)}
        domain.nodes, domain.n = labels, len(labels)
        domain.node_to_id = MappingProxyType(mapping)
        domain.source_mapping_identity = id(mapping)
        domain.registration_seconds = 0.0
        return domain

    @staticmethod
    def _incoming(outgoing, src, n):
        return _transpose(outgoing, n)


class LinearCSRSession(CSRSession):
    _csr_store = LinearCSRStore
