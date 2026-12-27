"""Basic EasyGraph Dataset"""

from __future__ import absolute_import

import abc
import filecmp
import hashlib
import os
import traceback

from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory

from ._snap import _publish
from .utils import download
from .utils import extract_archive
from .utils import get_download_dir
from .utils import makedirs


class EasyGraphDataset(object):
    r"""The basic EasyGraph dataset for creating graph datasets.
    If ``has_cache()`` succeeds, call ``load()``. Otherwise reuse the raw
    files or call ``download()`` when required. ``force_reload=True`` bypasses
    both checks. Run ``process()`` once, then call ``save()`` for a new load.
    Subclasses can override these methods to customize data processing.

    Parameters
    ----------
    name : str
        Name of the dataset
    url : str
        Url to download the raw dataset. Default: None
    raw_dir : str
        Specifying the directory that will store the
        downloaded data or the directory that
        already stores the input data.
        Default: ~/.EasyGraphData/
    save_dir : str
        Directory to save the processed dataset.
        Default: same as raw_dir
    hash_key : tuple
        A tuple of values as the input for the hash function.
        Users can distinguish instances (and their caches on the disk)
        from the same dataset class by comparing the hash values.
        Default: (), the corresponding hash value is ``'f9065fa7'``.
    force_reload : bool
        Whether to reload the dataset. Default: False
    verbose : bool
        Whether to print out progress information
    transform : callable, optional
        Transform to apply to the graph on each access.

    """

    def __init__(
        self,
        name,
        url=None,
        raw_dir=None,
        save_dir=None,
        hash_key=(),
        force_reload=False,
        verbose=False,
        transform=None,
    ):
        self._name = name
        self._url = url
        self._force_reload = force_reload
        self._verbose = verbose
        self._hash_key = hash_key
        self._hash = self._get_hash()
        self._transform = transform

        # if no dir is provided, the default EasyGraph download dir is used.
        if raw_dir is None:
            self._raw_dir = get_download_dir()
        else:
            self._raw_dir = raw_dir

        if save_dir is None:
            self._save_dir = self._raw_dir
        else:
            self._save_dir = save_dir
        self._load()

    def download(self):
        r"""Overwrite to realize your own logic of downloading data.

        It is recommended to download to the :obj:`self.raw_dir`
        folder. Can be ignored if the dataset is
        already in :obj:`self.raw_dir`.
        """
        pass

    def save(self):
        r"""Overwrite to realize your own logic of
        saving the processed dataset into files.

        It is recommended to use ``dgl.data.utils.save_graphs``
        to save dgl graph into files and use
        ``dgl.data.utils.save_info`` to save extra
        information into files.
        """
        pass

    def load(self):
        r"""Overwrite to realize your own logic of
        loading the saved dataset from files.

        It is recommended to use ``dgl.data.utils.load_graphs``
        to load dgl graph from files and use
        ``dgl.data.utils.load_info`` to load extra information
        into python dict object.
        """
        pass

    @abc.abstractmethod
    def process(self):
        r"""Overwrite to realize your own logic of processing the input data."""
        pass

    def has_cache(self):
        r"""Overwrite to realize your own logic of
        deciding whether there exists a cached dataset.

        By default False.
        """
        return False

    def _has_raw_data(self, path):
        """Subclasses with known inputs can check the individual files."""
        return os.path.isfile(path) or (os.path.isdir(path) and bool(os.listdir(path)))

    def _download(self):
        """Let download errors propagate so an incomplete load cannot succeed."""
        if not self._force_reload and self._has_raw_data(self.raw_path):
            return

        makedirs(self.raw_dir)
        self.download()

    def _load(self):
        """Recover unreadable caches without retrying errors in user processing."""
        load_flag = not self._force_reload and self.has_cache()
        if load_flag:
            try:
                self.load()
            except Exception:
                load_flag = False
                if self.verbose:
                    print(traceback.format_exc())
                    print("Loading from cache failed, re-processing.")

        self._needs_processing = True
        if not load_flag:
            self._download()
        if self._needs_processing:
            self.process()
            self._needs_processing = False
        if not load_flag:
            self.save()
            if self.verbose:
                print("Done saving data into cached files.")
        elif self.verbose:
            print("Done loading data from cached files.")

    def _get_hash(self):
        """Compute the hash of the input tuple

        Example
        -------
        Assume `self._hash_key = (10, False, True)`

        >>> hash_value = self._get_hash()
        >>> hash_value
        'a770b222'
        """
        hash_func = hashlib.sha1()
        hash_func.update(str(self._hash_key).encode("utf-8"))
        return hash_func.hexdigest()[:8]

    @property
    def url(self):
        r"""Get url to download the raw dataset."""
        return self._url

    @property
    def name(self):
        r"""Name of the dataset."""
        return self._name

    @property
    def raw_dir(self):
        r"""Raw file directory contains the input data folder."""
        return self._raw_dir

    @property
    def raw_path(self):
        r"""Directory contains the input data files.
        By default raw_path = os.path.join(self.raw_dir, self.name)
        """
        return os.path.join(self.raw_dir, self.name)

    @property
    def save_dir(self):
        r"""Directory to save the processed dataset."""
        return self._save_dir

    @property
    def save_path(self):
        r"""Path to save the processed dataset."""
        return os.path.join(self._save_dir)

    @property
    def verbose(self):
        r"""Whether to print information."""
        return self._verbose

    @property
    def hash(self):
        r"""Hash value for the dataset and the setting."""
        return self._hash

    @abc.abstractmethod
    def __getitem__(self, idx):
        r"""Gets the data object at index."""
        pass

    @abc.abstractmethod
    def __len__(self):
        r"""The number of examples in the dataset."""
        pass

    def __repr__(self):
        return f'Dataset("{self.name}"' + f" save_path={self.save_path})"


class EasyGraphBuiltinDataset(EasyGraphDataset):
    r"""The Basic EasyGraph Builtin Dataset.

    Parameters
    ----------
    name : str
        Name of the dataset.
    url : str
        Url to download the raw dataset.
    raw_dir : str
        Specifying the directory that will store the
        downloaded data or the directory that
        already stores the input data.
        Default: ~/.EasyGraphData/
    hash_key : tuple
        A tuple of values as the input for the hash function.
        Users can distinguish instances (and their caches on the disk)
        from the same dataset class by comparing the hash values.
    force_reload : bool
        Whether to reload the dataset. Default: False
    verbose : bool
        Whether to print out progress information. Default: True
    transform : callable, optional
        Transform to apply to the graph on each access.
    """

    _raw_files = ()
    _archive_suffix = ".zip"
    _needs_processing = False

    def __init__(
        self,
        name,
        url,
        raw_dir=None,
        hash_key=(),
        force_reload=False,
        verbose=True,
        transform=None,
        save_dir=None,
    ):
        super(EasyGraphBuiltinDataset, self).__init__(
            name,
            url=url,
            raw_dir=raw_dir,
            save_dir=save_dir,
            hash_key=hash_key,
            force_reload=force_reload,
            verbose=verbose,
            transform=transform,
        )

    def load(self):
        """Legacy cache markers alone cannot supply inputs to process()."""
        if not self._has_raw_data(self.raw_path):
            raise FileNotFoundError(f"Missing raw files for {self.name}")

    def _has_raw_data(self, path):
        if self._raw_files:
            files = self._raw_files
        elif self.name == "cora_binary":
            files = ("graphs.txt", "labels.txt", "pmpds.pkl")
        elif self.name in ("cora_v2", "citeseer", "pubmed"):
            parts = ("x", "y", "tx", "ty", "allx", "ally", "graph", "test.index")
            files = [f"ind.{self.name}.{part}" for part in parts]
        elif self.name == "ppi" and hasattr(self, "mode"):
            parts = ("graph.json", "labels.npy", "feats.npy", "graph_id.npy")
            files = [f"{self.mode}_{part}" for part in parts]
        else:
            return super()._has_raw_data(path)
        for filename in files:
            file_path = os.path.join(path, filename)
            if not os.path.isfile(file_path):
                return False
            # A single edgeless Cora graph can have a zero-byte edge list.
            if filename != "graphs.txt" and not os.path.getsize(file_path):
                return False
        return True

    def _fetch_archive(self, archive, extracted):
        download(self.url, path=archive)
        extract_archive(archive, extracted)

    def download(self):
        """Parse the staged inputs once before publishing the new cache."""
        if self.url is None:
            return
        filename = self.name + self._archive_suffix
        with TemporaryDirectory(dir=self.raw_dir) as tmp:
            archive = os.path.join(tmp, filename)
            extracted = os.path.join(tmp, self.name)
            self._fetch_archive(archive, extracted)
            if not self._has_raw_data(extracted):
                raise ValueError(f"Incomplete archive for {self.name}")
            pending = self._cache_updates(Path(extracted), Path(archive))

            # A direct download() must leave the already loaded graph alone.
            dataset = self if self._needs_processing else copy(self)
            raw_dir, save_dir = self._raw_dir, self._save_dir
            dataset._raw_dir = tmp
            if save_dir == raw_dir:  # PPI reads its inputs via save_path.
                dataset._save_dir = tmp
            try:
                dataset.process()
            finally:
                dataset._raw_dir, dataset._save_dir = raw_dir, save_dir

            for target in pending:
                target.parent.mkdir(parents=True, exist_ok=True)
            _publish(pending)
            self._needs_processing = False

    def _cache_updates(self, extracted, archive):
        """Check for conflicts before building a graph or moving any files."""
        raw = Path(self.raw_path)
        cached = Path(self.raw_dir) / archive.name
        pending = {}
        new_directory = not raw.exists()
        files = () if new_directory else extracted.rglob("*")
        for source in files:
            if not source.is_file():
                continue
            target = raw / source.relative_to(extracted)
            if not self._force_reload and target.is_file() and target.stat().st_size:
                if filecmp.cmp(source, target, shallow=False):
                    continue
                if self.name == "reddit" and cached.is_file():
                    # Reddit falls back here after a failed local ZIP recovery.
                    # Serve the staged graph without changing either local copy.
                    return {}
                raise ValueError(
                    f"{target} differs from the download. "
                    "Use force_reload=True to replace existing data."
                )
            pending[target] = source
        if self._force_reload or not cached.exists() or not cached.stat().st_size:
            pending[cached] = archive
        if new_directory:
            # Install the entire new directory last, so only files need rollback.
            pending[raw] = extracted
        return pending
