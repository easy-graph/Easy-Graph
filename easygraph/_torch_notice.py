"""Installation notice for environments without PyTorch."""

import sys
import warnings


PYTORCH_INSTALL_URL = "https://pytorch.org/get-started/locally/"


def warn_missing_torch():
    warnings.warn(
        "EasyGraph: PyTorch is not installed for Python {}.{}. Core graph "
        "algorithms and the C++ backend remain available. For PyTorch-based "
        "features, install a compatible build using {} and restart Python.".format(
            sys.version_info.major, sys.version_info.minor, PYTORCH_INSTALL_URL
        ),
        UserWarning,
        stacklevel=2,
    )
