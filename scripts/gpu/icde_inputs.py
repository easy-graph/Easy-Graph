"""Verify and load the seven EGGPU ICDE CSR archives without a network call."""

import hashlib

from pathlib import Path

import numpy as np


# Zenodo 24134345, datasets.json version 1.0.0
# SHA256 of the source manifest is acf94778bda47c03ca2477068438619f55386dd2d36dda32d3631a9fe4fc49dd
# Each record is (vertices, arcs, directed, offset SHA256, index SHA256, weight SHA256).
DATASETS = {
    "EP": (
        75879,
        508837,
        True,
        "375c0caa7d48d6d83ccc1f0999a6fdbea2188c17ee278c83698035c53f75be32",
        "22ee28285e20dba428e9352e6e85e6b35f73cdf83fa1760ba7edca8db49f6eb9",
        "c89da8e0a9b66ffffb74c9ff151c0b10369ee4360201dba48833bf7b77c4fba6",
    ),
    "LJ": (
        4847571,
        68475391,
        True,
        "c87112805ff0cbd6522c6e1846d55ab6a3239a791ec726e1bddfbc0b599cda5f",
        "bc2f8f12740b2d592f4966a8ff4ede57bd57e39e88f9f0b5b76e3c40b1356bd6",
        "cb5bcc830f8a3a04cba38f45e21efc2355acf7f2c7cdcd813e5b15f2aa80aa68",
    ),
    "OR": (
        2997166,
        212698418,
        False,
        "d757999c9f2c56a674939df13146e4dd49bac26a602f48f947e7e0133b6ddb74",
        "77037087cd93214a9deccfba0d2f4415d44f9c9e7c2036a1e33e39e7c32b4805",
        "8a889efd189aac1771adbef559979c7fa1c15904dda7aa8e70dd4088d447cb8b",
    ),
    "TW": (
        41652230,
        1468364884,
        True,
        "bc0057cc4788ddc45d9ec2d416da249e172a72135d479b82a34ab3b7cec463a8",
        "605d18bbd6df17dabb7d17256bc9924995e6f56fc087b525174c0859b46ae77b",
        "b926d5c7234eb9489e349546d8af19e5c6425845fec6a702ba1e3627ce261f95",
    ),
    "IN": (
        7414866,
        191606827,
        True,
        "1e5d839e17dbf4fec57285fcc654d6f66f995b6c32ac10547da2ecab63a76217",
        "5ec8800637c05c7bfaa6ceda0bad7f89ac7e3ecbce8b4ac8580000ca5faa379d",
        "7be6d005329034c14a0c6088123affefb9f42a0075f74b0e5e4bdc1ade9010a4",
    ),
    "UK": (
        18520486,
        292243663,
        True,
        "9f67d77a34a550856fc4d3693828257ccedf09874c1ebd67331edf9bd10957c8",
        "3f18b486895b144d85d2c260567b9ff90b5b449917cfc3a666f1328d61c4f460",
        "303e4a8e0875cf5d15fab6f58bf2a0da24d249f7552eb833a5069e7f2782e071",
    ),
    "US": (
        23947347,
        57708624,
        False,
        "709111d5faff7d7e0c1f91fd8b1a3c8e731cffce8eb9091bc04e42f1db591aec",
        "d2f2702567d4b274174f42a09678a170173bf229b2dcf14b13dfbc5b76d9526e",
        "b487a1fc45fa894d0ee3f37d9bc162023c7a01c011ea27fe0ec708bd9d582c45",
    ),
}


def read_array(folder, field, dtype, count, digest):
    source = folder / (field + ".bin")
    if source.stat().st_size != count * np.dtype(dtype).itemsize:
        raise ValueError(f"{field}.bin has an unexpected length")
    data = np.memmap(source, dtype=dtype, mode="r")
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{field}.bin failed SHA-256 verification")
    return data


def read_dataset(directory, *, preserve_fp64=False):
    """Load verified arrays, optionally retaining the original FP64 weight mapping."""
    directory = Path(directory)
    size = (directory / "offsets.bin").stat().st_size
    records = [(key, row) for key, row in DATASETS.items() if (row[0] + 1) * 4 == size]
    if len(records) != 1:
        raise ValueError("Expected a published EGGPU graph with a known offset length")
    key, (n, m, directed, *digests) = records[0]
    row = read_array(directory, "offsets", "<i4", n + 1, digests[0])
    col = read_array(directory, "indices", "<i4", m, digests[1])
    weight = read_array(directory, "weights", "<f8", m, digests[2])
    # The verified w16-v1 archive has exact integer weights in [1,16].
    cost = weight if preserve_fp64 else weight.astype(np.uint8)
    receipt = {
        "graph": key,
        "vertices": n,
        "stored_arcs": m,
        "directed": directed,
        "weight_scheme": "w16-v1",
        "record": 24134345,
        "sha256": dict(zip(("offsets", "indices", "weights"), digests)),
    }
    return (row, col, cost), receipt
