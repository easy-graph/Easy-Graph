"""Device placement and completion for independently submitted row shards."""


class UnsupportedInput(Exception):
    """The public CPU implementation must handle this input's semantics."""


def split_rows(count, devices):
    used = min(count, len(devices))
    for i, device in enumerate(devices[:used]):
        yield device, i * count // used, (i + 1) * count // used


def host_parts(pending):
    """Wait for previously submitted device shards in public output order."""
    import cupy as cp

    result = []
    for device, array in pending:
        with cp.cuda.Device(device):
            result.append(array.get())
    return result
