"""Core graph helpers. Resolve conversion, file and logging tools on demand."""

from ._exports import deferred_exports as _deferred_exports
from .decorators import *
from .exception import *
from .misc import *
from .sparse import *


__getattr__, __dir__, _utility_export = _deferred_exports(
    globals(),
    (
        "alias",
        "convert_class",
        "convert_to_matrix",
        "download",
        "HIF",
        "index_of_node",
        "logging",
        "mapped_queue",
        "relabel",
        "type_change",
    ),
    optional=("fastjsonschema", "requests"),
)
