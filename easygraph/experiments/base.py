import abc
import logging
import math
import time

from copy import deepcopy
from numbers import Number
from pathlib import Path
from tempfile import mkdtemp
from typing import Callable
from typing import Optional
from typing import Union

import optuna
import torch
import torch.nn as nn

from optuna.samplers import TPESampler

from easygraph.classes.base import load_structure
from easygraph.ml_metrics import BaseEvaluator
from easygraph.utils import default_log_formatter


def _study_path(parent, name):
    """Only use direct children, including when reusing an existing study."""
    if isinstance(name, Path):
        name = str(name)
    if (
        not isinstance(name, str)
        or not name.strip()
        or name.endswith((".", " "))
        or any(c in name for c in "/\\:\0")
    ):
        raise ValueError("Expected a single study directory or file name.")
    path = parent / name
    if path.parent != parent or path.is_symlink() or path.resolve() != path:
        raise ValueError(f"Unsafe study path: {path}")
    return path


class BaseTask:
    r"""The base class of Auto-experiment in EasyGraph.

    Args:
        ``work_root`` (``Optional[Union[str, Path]]``): User's work root to store all studies.
        ``data`` (``dict``): The dictionary to store input data that used in the experiment.
        ``model_builder`` (``Callable``): The function to build a model with a fixed parameter ``trial``.
        ``train_builder`` (``Callable``): The function to build a training configuration with two fixed parameters ``trial`` and ``model``.
        ``evaluator`` (``eg.ml_metrics.BaseEvaluator``): The EasyGraph evaluator object to evaluate performance of the model in the experiment.
        ``device`` (``torch.device``): The target device to run the experiment.
        ``structure_builder`` (``Optional[Callable]``): The function to build a structure with a fixed parameter ``trial``. The structure can be ``eg.Graph``, ``eg.DiGraph``, ``eg.BiGraph``, and ``eg.Hypergraph``.
        ``study_name`` (``Optional[str]``): A single directory name under ``work_root``. Defaults to a unique timestamped directory.
        ``overwrite`` (``bool``): Reset the existing study log. Each run keeps its own checkpoints. Defaults to ``True``.
    """

    def __init__(
        self,
        work_root: Optional[Union[str, Path]],
        data: dict,
        model_builder: Callable,
        train_builder: Callable,
        evaluator: BaseEvaluator,
        device: torch.device,
        structure_builder: Optional[Callable] = None,
        study_name: Optional[str] = None,
        overwrite: bool = True,
    ):
        self.data = data
        self.model_builder = model_builder
        self.train_builder = train_builder
        self.structure_builder = structure_builder
        self.evaluator = evaluator
        self.device = device
        self.study = None
        work_root = Path(work_root)
        if not work_root.parent.is_dir():
            raise ValueError(f"The work_root {work_root} does not exist.")
        work_root.mkdir(exist_ok=True)
        work_root = work_root.resolve(strict=True)
        if study_name is None:
            prefix = time.strftime("%Y-%m-%d--%H-%M-%S-")
            self.study_root = Path(mkdtemp(prefix=prefix, dir=work_root))
        else:
            self.study_root = _study_path(work_root, study_name)
            self.study_root.mkdir(exist_ok=True)
        self.study_name = self.study_root.name
        self.log_file = _study_path(self.study_root, "log.txt")
        if self.log_file.exists():
            if not self.log_file.is_file() or self.log_file.stat().st_nlink != 1:
                raise ValueError(f"Unsafe study log: {self.log_file}")
            with self.log_file.open("rb") as log:
                if b"-> Logs will be saved to " not in log.readline(128):
                    raise ValueError(f"Unrecognized study log: {self.log_file}")
        elif overwrite and any(self.study_root.iterdir()):
            raise ValueError(f"Unrecognized study directory: {self.study_root}")
        self.cache_root = self._new_run_cache()
        # configure logging
        self.logger = logging.Logger("optuna", level=logging.INFO)
        self.logger.parent = optuna.logging.get_logger("optuna")
        out_file_handler = logging.FileHandler(
            self.log_file, mode="w" if overwrite else "a", encoding="utf8"
        )
        out_file_handler.setFormatter(default_log_formatter())
        self.logger.addHandler(out_file_handler)
        self.logger.info(f"Logs will be saved to {self.log_file.absolute()}")

    def _new_run_cache(self):
        cache = _study_path(self.study_root, "cache")
        cache.mkdir(exist_ok=True)
        return Path(mkdtemp(prefix="run-", dir=cache))

    def experiment(self, trial: optuna.Trial):
        r"""Run the experiment for a given trial.

        Args:
            ``trial`` (``optuna.Trial``): The ``optuna.Trial`` object.
        """
        if self.structure_builder is not None:
            self.data["structure"] = self.structure_builder(trial).to(self.device)
        model = self.model_builder(trial).to(self.device)
        train_configs: dict = self.train_builder(trial, model)
        assert "optimizer" in train_configs.keys()
        optimizer = train_configs["optimizer"]
        assert "criterion" in train_configs.keys()
        criterion = train_configs["criterion"]
        scheduler = train_configs.get("scheduler", None)

        maximize = self.direction == "maximize"
        best_score = None
        for epoch in range(self.max_epoch):
            self.train(self.data, model, optimizer, criterion)
            val_res = float(self.validate(self.data, model))
            trial.report(val_res, epoch)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()
            if scheduler is not None:
                scheduler.step()
            if math.isnan(val_res):
                continue
            if best_score is None or (
                val_res > best_score if maximize else val_res < best_score
            ):
                best_score = val_res
                best_model = deepcopy(model)
        if best_score is None:
            raise ValueError("This trial produced no validation score.")
        model_path = _study_path(self.cache_root, f"{trial.number}_model.pth")
        structure_path = _study_path(self.cache_root, f"{trial.number}_structure.dhg")
        with open(model_path, "wb") as f:
            torch.save(best_model.cpu().state_dict(), f)
        self.data["structure"].save(structure_path)
        return best_score

    def _remove_cached_data(self):
        r"""Remove cached models and structures."""
        if self.study is not None:
            best = self.study.best_trial.number
            trials = self.study.get_trials(
                deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,)
            )
            for trial in trials:
                if trial.number != best:
                    for suffix in ("model.pth", "structure.dhg"):
                        path = _study_path(self.cache_root, f"{trial.number}_{suffix}")
                        path.unlink(missing_ok=True)

    def run(self, max_epoch: int, num_trials: int = 1, direction: str = "maximize"):
        r"""Run experiments with automatically hyper-parameter tuning.

        Args:
            ``max_epoch`` (``int``): The maximum number of epochs to train for each experiment.
            ``num_trials`` (``int``): The number of trials to run. Defaults to ``1``.
            ``direction`` (``str``): The direction to optimize. Defaults to ``"maximize"``.
        """
        # Each new Optuna study starts numbering trials at zero.
        if self.study is not None:
            self.cache_root = self._new_run_cache()
        self.logger.info(f"Files in training will be saved in {self.cache_root}")
        seed = torch.initial_seed() % (2**32)
        self.logger.info(f"Random seed is {seed}")
        sampler = TPESampler(seed=seed)
        self.max_epoch, self.direction = max_epoch, direction
        self.study = optuna.create_study(direction=direction, sampler=sampler)
        self.study.optimize(self.experiment, n_trials=num_trials, timeout=600)

        self._remove_cached_data()
        self.best_trial = self.study.best_trial
        number = self.best_trial.number
        self.best_model = self.model_builder(self.best_trial)
        model_path = _study_path(self.cache_root, f"{number}_model.pth")
        self.best_model.load_state_dict(torch.load(model_path))
        self.best_structure = load_structure(
            _study_path(self.cache_root, f"{number}_structure.dhg")
        )
        self.best_model = self.best_model.to(self.device)
        self.best_structure = self.best_structure.to(self.device)

        self.logger.info("Best trial:")
        self.logger.info(f"\tValue: {self.best_trial.value:.3f}")
        self.logger.info(f"\tParams:")
        for key, value in self.best_trial.params.items():
            self.logger.info(f"\t\t{key} |-> {value}")
        test_res = self.test()
        self.logger.info(f"Final test results:")
        for key, value in test_res.items():
            score = f"{value:.3f}" if isinstance(value, Number) else str(value)
            self.logger.info(f"\t{key} |-> {score}")

    @abc.abstractmethod
    def train(
        self,
        data: dict,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
    ):
        r"""Train model for one epoch.

        Args:
            ``data`` (``dict``): The input data.
            ``model`` (``nn.Module``): The model.
            ``optimizer`` (``torch.optim.Optimizer``): The model optimizer.
            ``criterion`` (``nn.Module``): The loss function.
        """

    @torch.no_grad()
    @abc.abstractmethod
    def validate(
        self,
        data: dict,
        model: nn.Module,
    ):
        r"""Validate the model.

        Args:
            ``data`` (``dict``): The input data.
            ``model`` (``nn.Module``): The model.
        """

    @torch.no_grad()
    @abc.abstractmethod
    def test(self, data: Optional[dict] = None, model: Optional[nn.Module] = None):
        r"""Test the model.

        Args:
            ``data`` (``dict``, optional): The input data if set to ``None``, the specified ``data`` in the initialization of the experiments will be used. Defaults to ``None``.
            ``model`` (``nn.Module``, optional): The model if set to ``None``, the trained best model will be used. Defaults to ``None``.
        """
