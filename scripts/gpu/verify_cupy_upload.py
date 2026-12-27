"""Exercise the public staging path and its CuPy-owned CUDA allocation.

Run in a fresh process with --devices 0 or --devices 1,0. Device numbers
are relative to CUDA_VISIBLE_DEVICES. This test does not reset GPU contexts.
"""
import argparse
import json

from unittest.mock import patch

import numpy as np


def check(device):
    import cpp_easygraph as cpp
    import cupy as cp

    from easygraph.gpu import _cooperative_cuda as cuda

    upload = cpp._graph_upload
    rng = np.random.default_rng(20261217)
    checked = 0
    with cp.cuda.Device(device):
        original = cp.cuda.get_current_stream()
        for stream in (cp.cuda.Stream.null, cp.cuda.Stream(non_blocking=True)):
            with stream:
                for dtype in ("?", "i4", "u1", "i8", "u2", "f4", "f8"):
                    sizes = [(128 << 10), (1 << 20) + 77]
                    if dtype in ("i4", "u1", "f8"):
                        sizes.extend([(32 << 20), (35 << 20) + 11])
                    for size in sizes:
                        n = size // np.dtype(dtype).itemsize
                        values = rng.integers(0, 127, n, dtype="u1").astype(dtype)
                        values.flags.writeable = False
                        assert upload(values[::-1]) is None
                        expected = values.copy()
                        with patch.object(cpp, "_graph_upload", wraps=upload) as hit:
                            result = cuda.upload_vector(values)
                            assert hit.call_count == int(values.nbytes >= 32 << 20)
                        assert (
                            result.device.id == device and result.dtype == values.dtype
                        )
                        assert (
                            result.shape == values.shape and result.flags.c_contiguous
                        )
                        values.flags.writeable = True
                        values.fill(0)
                        np.testing.assert_array_equal(
                            result.get(stream=stream), expected
                        )
                        assert cp.cuda.get_current_stream().ptr == stream.ptr
                        checked += 1
                        del result, expected, values
            assert cp.cuda.get_current_stream().ptr == original.ptr
        for bad in (
            np.zeros(4096, np.int32),
            np.zeros(1 << 16, dtype=">i4" if np.little_endian else "<i4"),
            np.zeros(1 << 16, dtype="c8"),
            np.zeros((256, 256), dtype="i4"),
            np.zeros((1 << 19) + 1, dtype="u1")[1:].view("i4"),
        ):
            assert upload(bad) is None
        sample = np.arange((1 << 23) + 5, dtype=np.int32)
        # A custom host pinning budget must not prevent a fitting result
        # or hide unrelated errors in a replacement allocator.
        with patch.object(cp.cuda, "alloc_pinned_memory", side_effect=MemoryError()):
            fallback = cuda.upload_vector(sample)
        np.testing.assert_array_equal(fallback.get(), sample)
        del fallback
        with patch.object(
            cp.cuda, "alloc_pinned_memory", side_effect=ValueError("test")
        ):
            try:
                cuda.upload_vector(sample)
            except ValueError as error:
                assert str(error) == "test"
            else:
                raise AssertionError("Unexpected allocator exception was suppressed")
        # Private limits must still apply to the result, even when CUDA
        # itself has enough free memory for a larger allocation.
        pool = cp.cuda.MemoryPool()
        pool.set_limit(size=4 << 20)
        with cp.cuda.using_allocator(pool.malloc):
            try:
                cuda.upload_vector(sample)
            except cp.cuda.memory.OutOfMemoryError:
                pass
            else:
                raise AssertionError("CuPy allocator limit was bypassed")
        with patch.object(cpp, "_graph_upload", return_value=None):
            got = cuda.upload_vector(sample)
            np.testing.assert_array_equal(got.get(), sample)
            del got
        with patch.object(cpp, "_graph_upload", wraps=upload) as hit:
            for data, target in ((sample[::-1], np.int32), (sample, np.float64)):
                got = cuda.upload_vector(data, target)
                np.testing.assert_array_equal(got.get(), data.astype(target))
                del got
            assert not hit.called
        if hasattr(cp.cuda.Stream, "ptds"):
            with cp.cuda.Stream.ptds:
                assert upload(sample) is None
        if hasattr(cp.cuda.Stream, "begin_capture"):
            with cp.cuda.Stream(non_blocking=True) as stream:
                buf = cp.zeros(12, dtype="u1")
                stream.synchronize()
                stream.begin_capture()
                try:
                    buf.data.memset_async(0, buf.nbytes, stream)
                    assert upload(sample) is None
                finally:
                    graph = stream.end_capture()
                graph.launch(stream)
                stream.synchronize()
        assert cp.cuda.get_current_stream().ptr == original.ptr
        assert cp.cuda.runtime.getDevice() == device
    return {"device": device, "columns": checked, "allocator_limit": True}


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    import cupy as cp

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", default="0")
    args = parser.parse_args()
    picked = tuple(int(d) for d in args.devices.split(","))
    assert picked and len(set(picked)) == len(picked)
    assert all(0 <= d < cp.cuda.runtime.getDeviceCount() for d in picked)
    current = cp.cuda.runtime.getDevice()
    for device in picked:
        print(json.dumps(check(device), sort_keys=True))
        assert cp.cuda.runtime.getDevice() == current


if __name__ == "__main__":
    main()
