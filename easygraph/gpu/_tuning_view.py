"""Bounded, ordered selections for a single operation's timing key."""

from collections.abc import Iterator


_LOCAL = object()


def selection(graph, items):
    import numpy as np

    if isinstance(items, range):
        return items if len(items) > 256 else tuple(items)
    if isinstance(items, Iterator) or not (
        isinstance(items, (list, tuple))
        or isinstance(items, np.ndarray)
        and items.ndim == 1
        and items.dtype.kind in "iu"
    ):
        raise TypeError("Expected a reusable selection")
    positions = graph._index if getattr(graph, "_compact_csr", False) else None
    if getattr(graph, "_eggpu_bulk_csr", False):
        positions = graph.adj.index
    if len(items) <= 256:
        if positions is None:
            return tuple(items)
        return tuple(map(positions.__getitem__, items))

    # The workflow compiler may have frozen a range into a tuple already.
    # Recognize the same ordered progression, including negative strides.
    def integer(x):
        if type(x) is int:
            return x
        if positions is not None:
            return positions[x]
        return int(x) if isinstance(x, np.integer) else None

    start, second = map(integer, items[:2])
    if start is not None and second is not None:
        step = second - start
        if step:
            span = range(start, start + step * len(items), step)
            if all(integer(x) == y for x, y in zip(items, span)):
                return span

    # Use the file format's label encoding, with fixed batch boundaries
    # independent of the input container. Duplicates and order both matter.
    from hashlib import sha256

    from ._tuning_file import _encode
    from ._tuning_file import _simple

    digest = sha256()
    nodes = None
    for lo in range(0, len(items), 1024):
        block = items[lo : lo + 1024]
        if positions is not None:
            digest.update(_encode({"tuple": list(map(integer, block))}))
            continue
        try:
            encoded = _encode(_simple(tuple(block)))
        except (TypeError, ValueError, OverflowError):
            # Equal labels resolve to the same graph-owned attribute dict
            # for this generation. Do not materialize a second node index.
            nodes = getattr(graph, "_node", None)
            if nodes is None:
                raise
            encoded = _encode({"local": [id(nodes[x]) for x in block]})
        digest.update(encoded)
    # A portable graph may have been queried via an opaque, equal label.
    # Never persist a key derived from process-local object identities.
    return digest.digest() if nodes is None else (_LOCAL, digest.digest())
