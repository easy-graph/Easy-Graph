"""Normalize community members without changing community indices."""

import warnings

from easygraph.functions._node_checks import warn_missing


def known_communities(G, groups, *, require_nonempty=False):
    result = []
    warned = False
    for group in groups:
        valid = set()
        for v in group:
            if v in G:
                valid.add(v)
            elif not warned:
                warn_missing(v, hint="Skipping missing community members.")
                warned = True
        if require_nonempty and not valid:
            if not warned:
                warnings.warn(
                    "MaxD requires at least two nonempty communities.", stacklevel=4
                )
            return []
        result.append(valid)
    return result
