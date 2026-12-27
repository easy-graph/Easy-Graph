"""Exclusive file creation and bounded array writes for CSR graph archives."""

import os

from contextlib import contextmanager


@contextmanager
def _new(path, binary=False):
    if path is None:
        yield None
        return
    created = None
    try:
        with open(
            path,
            "xb" if binary else "x",
            encoding=None if binary else "utf-8",
            opener=lambda name, flags: os.open(name, flags, 0o600),
        ) as stream:
            created = os.fstat(stream.fileno())
            yield stream
    except BaseException:
        # An interrupted write must not leave a plausible partial archive.
        try:
            if created is not None and os.path.samestat(created, os.lstat(path)):
                path.unlink()
        except OSError:
            pass
        raise


def write_array(archive, key, values):
    import numpy as np

    with archive.open(key + ".npy", "w", force_zip64=True) as dest:
        if isinstance(values, range):
            np.lib.format.write_array_header_1_0(
                dest, {"descr": "<i8", "fortran_order": False, "shape": (len(values),)}
            )
            for lo in range(0, len(values), 1 << 18):
                block = np.arange(lo, min(len(values), lo + (1 << 18)), dtype="<i8")
                dest.write(memoryview(block).cast("B"))
        elif (
            type(values) is np.ndarray
            and values.ndim == 1
            and values.nbytes >= 1 << 18
            and values.dtype.kind in "biuf"
            and values.dtype.itemsize <= 8
            and values.dtype.metadata is None
            and (values.flags.c_contiguous or not values.strides[0])
        ):
            # ZIP accepts a buffer. Avoid the full temporary byte string
            # made by np.save for each chunk of a file-like destination.
            np.lib.format.write_array_header_1_0(
                dest,
                {
                    "descr": values.dtype.str,
                    "fortran_order": False,
                    "shape": values.shape,
                },
            )
            if not values.strides[0]:
                # Unweighted graphs store a broadcast column of unit costs.
                block = values[:1].tobytes() * ((1 << 18) // values.itemsize)
                for start in range(0, values.nbytes, len(block)):
                    dest.write(block[: values.nbytes - start])
            else:
                source = memoryview(values).cast("B")
                # Freeze each mutable chunk before computing the ZIP CRC.
                # The graph version is checked again after all writes.
                chunk = 1 << 20
                for start in range(0, len(source), chunk):
                    part = source[start : start + chunk]
                    dest.write(part if source.readonly else part.tobytes())
        else:
            np.save(dest, values, allow_pickle=False)
