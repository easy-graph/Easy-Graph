"""Partition files and snapshot metadata for the native CSR loader."""

from .partition_manifest import MANIFEST_FORMAT
from .partition_manifest import MANIFEST_VERSION
from .partition_manifest import ArrayFile
from .partition_manifest import ManifestContentError
from .partition_manifest import ManifestError
from .partition_manifest import ManifestFileError
from .partition_manifest import ManifestPartitionMetadata
from .partition_manifest import ManifestPathError
from .partition_manifest import ManifestValidationReport
from .partition_manifest import PartitionedCSRManifest
from .partition_manifest import build_tiny_partition_fixture
from .partition_manifest import load_partition_manifest
from .partition_manifest import write_array_stream
from .state import GraphSnapshot
from .state import PartitionMetadata
from .state import ViewKey
from .state import validate_partition_set


__all__ = [
    "ArrayFile",
    "GraphSnapshot",
    "MANIFEST_FORMAT",
    "MANIFEST_VERSION",
    "ManifestContentError",
    "ManifestError",
    "ManifestFileError",
    "ManifestPartitionMetadata",
    "ManifestPathError",
    "ManifestValidationReport",
    "PartitionMetadata",
    "PartitionedCSRManifest",
    "ViewKey",
    "build_tiny_partition_fixture",
    "load_partition_manifest",
    "write_array_stream",
    "validate_partition_set",
]
