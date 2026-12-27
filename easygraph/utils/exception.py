"""Compatibility imports for callers using easygraph.utils.exception."""

from easygraph.exception import EasyGraphError
from easygraph.exception import EasyGraphException
from easygraph.exception import EasyGraphNotImplemented
from easygraph.exception import EasyGraphPointlessConcept
from easygraph.exception import EdgeNotFound


__all__ = [
    "EasyGraphException",
    "EasyGraphError",
    "EasyGraphNotImplemented",
    "EasyGraphPointlessConcept",
    "EdgeNotFound",
]
