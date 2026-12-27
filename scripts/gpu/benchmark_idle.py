"""Preflight shared by the three installed-wheel benchmark drivers."""

import argparse
import math
import time


def _timeout(value):
    seconds = float(value)
    if not math.isfinite(seconds) or seconds < 0:
        raise argparse.ArgumentTypeError(
            "expected a finite nonnegative time in seconds"
        )
    return seconds


def add_wait(parser):
    parser.add_argument(
        "--wait",
        type=_timeout,
        default=3.0,
        help=(
            "Seconds to wait for idle readings before timing (default 3, 0 checks once)"
        ),
    )


def check_devices(backend, devices, count):
    """Require a real cooperative placement for each GPU step."""
    if backend != "cooperative" or not devices:
        raise RuntimeError(
            f"Expected cooperative execution, got {backend} on {devices}"
        )
    if (
        any(type(d) is not int or d < 0 for d in devices)
        or len(set(devices)) != len(devices)
        or (count is not None and len(devices) != count)
    ):
        raise RuntimeError(f"Unexpected CUDA placement {devices} for count={count}")


def ready(read, width, wait, *, prefix=False):
    """Observe the requested allocation before opening a result file.

    A completed benchmark can leave one more busy NVML sample. Wait for
    a real idle observation. This neither reserves devices nor masks them.
    """
    if width < 1 or not math.isfinite(wait) or wait < 0:
        raise ValueError("Invalid device count or wait interval")
    deadline = time.monotonic() + wait
    while True:
        info = read()
        compatible = [
            card
            for card in info.devices
            if card.supported and (not prefix or card.id in range(width))
        ]
        if len({card.id for card in compatible}) != len(compatible):
            raise ValueError("Duplicate logical device IDs in eg.gpu.info()")
        if len(compatible) < width:
            target = f"IDs 0 through {width - 1}" if prefix else f"{width} GPU(s)"
            raise ValueError(
                f"Requested {target} beyond compatible devices. See eg.gpu.info()"
            )
        if sum(card.idle is True for card in compatible) >= width:
            return info
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            busy = [card.id for card in compatible if card.idle is False]
            unknown = [card.id for card in compatible if card.idle is None]
            raise TimeoutError(
                f"Need {width} idle GPU(s) within {wait:g}s. Busy IDs {busy}, "
                f"unknown load {unknown}. Check eg.gpu.info() or use --wait."
            )
        time.sleep(min(0.4, remaining))
