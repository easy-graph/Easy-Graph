"""File handling for SNAP integer edge lists."""

import gzip
import os
import shutil
import zlib

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory


_BAD_DATA = (gzip.BadGzipFile, EOFError, zlib.error, ValueError)


def has_data(path):
    return path.is_file() and path.stat().st_size > 0


def _publish(pending):
    """Roll back earlier replacements if a later file cannot be published."""
    with ExitStack() as rollback:
        for target, staged in pending.items():
            backup = None
            if len(pending) > 1 and target.exists():
                backup = staged.with_name(staged.name + ".old")
                try:
                    os.link(target, backup)
                except OSError:
                    shutil.copy2(target, backup)
            os.replace(staged, target)
            if backup is None:
                rollback.callback(target.unlink)
            else:
                rollback.callback(os.replace, backup, target)
        rollback.pop_all()


def _extract(archive, staged):
    with gzip.open(archive, "rb") as src, staged.open("wb") as dst:
        shutil.copyfileobj(src, dst, 1 << 20)
    if not has_data(staged):
        raise gzip.BadGzipFile(f"Empty edge list in {archive.name}")
    with staged.open() as lines:
        read_edges(None, lines)


def _matches(archive, target):
    # A gzip trailer describes only the last member, and equal sizes alone
    # cannot establish that a legacy extraction belongs to this archive.
    with gzip.open(archive, "rb") as src, target.open("rb") as dst:
        while True:
            chunk = src.read(1 << 20)
            if chunk != dst.read(1 << 20):
                return False
            if not chunk:
                return True


def prepare_edge_list(dataset):
    """Recover interrupted RoadNet/Web-Google extractions from a local archive."""
    target = Path(dataset.raw_path) / (dataset.name + ".txt")
    archive = Path(dataset.raw_dir) / (target.name + ".gz")
    if dataset._force_reload:
        dataset.download()
        return
    if not has_data(archive):
        if not has_data(target):
            dataset.download()
        return

    try:
        if has_data(target) and _matches(archive, target):
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as tmp:
            staged = Path(tmp) / target.name
            _extract(archive, staged)
            os.replace(staged, target)
    except _BAD_DATA:
        dataset.download()


def download_gzip(
    download,
    directory,
    files,
    extract_to=None,
    *,
    graph_type=None,
    metadata=None,
    force=True,
):
    """Validate before publishing. Read the edge file before any node metadata.

    For gzip-backed datasets, build the graph in the validating pass. A direct
    download() without a graph type only needs to validate the new files.
    """
    root = Path(directory)
    pending = {}
    graph = None

    def parse(archive):
        nonlocal graph
        with gzip.open(archive, "rt", encoding="utf-8") as lines:
            if not lines.buffer.peek(1):
                raise gzip.BadGzipFile(f"Empty file in {archive.name}")
            if metadata and archive.name in metadata:
                nodes = graph.nodes if graph is not None else {}
                metadata[archive.name](nodes, lines)
            else:
                # An incomplete stream may already have supplied whole batches.
                graph = graph_type() if graph_type is not None else None
                read_edges(graph, lines)

    with ExitStack() as stack:
        for name, url in files.items():
            target = root / name
            if not force and has_data(target):
                if graph_type is None:
                    continue
                try:
                    parse(target)
                    continue
                except _BAD_DATA:
                    # Retry only this cached file, never a failed fresh download.
                    pass
            if not pending:
                root.mkdir(parents=True, exist_ok=True)
                tmp = Path(stack.enter_context(TemporaryDirectory(dir=root)))
            archive = tmp / name
            download(url, path=str(archive))
            pending[target] = archive
            if extract_to is not None:
                text = Path(extract_to) / name[:-3]
                text.parent.mkdir(parents=True, exist_ok=True)
                _extract(archive, tmp / text.name)
                pending[text] = tmp / text.name
            else:
                parse(archive)
        _publish(pending)
    return graph


def read_edges(graph, lines):
    """Read in bounded batches, or validate without building a graph if None."""
    batch = []
    found = False
    for line in lines:
        if line.startswith("#") or line.isspace():
            continue
        u, v = map(int, line.split())
        if graph is None:
            found = True
            continue
        batch.append((u, v))
        if len(batch) == 1 << 16:
            graph.add_edges_from(batch)
            batch.clear()
    if batch:
        graph.add_edges_from(batch)
    if not (found or graph):
        raise ValueError("Empty SNAP edge list")
