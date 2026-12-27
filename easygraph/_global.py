from pathlib import Path


_CACHE_DIR = ".easygraph"


def get_eg_cache_root():
    """Create the cache directory only when a caller requests it."""
    root = Path.home() / _CACHE_DIR
    root.mkdir(parents=True, exist_ok=True)
    return root


AUTHOR_EMAIL = "bdye22@m.fudan.edu.cn"
# global paths
CACHE_ROOT = Path.home() / _CACHE_DIR
DATASETS_ROOT = CACHE_ROOT / "datasets"
REMOTE_ROOT = "https://download.moon-lab.tech:28501/"
REMOTE_DATASETS_ROOT = REMOTE_ROOT + "datasets/"
