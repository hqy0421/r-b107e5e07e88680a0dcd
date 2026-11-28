import os
from typing import Any, Callable, List, Optional, Tuple
from uuid import uuid4

import fsspec
from fsspec.implementations.dirfs import DirFileSystem
from triad import assert_or_throw

from tune.api.factory import (
    TUNE_OBJECT_FACTORY,
    parse_iterative_objective,
    parse_monitor,
    parse_noniterative_local_optimizer,
    parse_noniterative_objective,
    parse_noniterative_stopper,
)
from tune.concepts.dataset import StudyResult, TuneDataset
from tune.concepts.flow import TrialReport
from tune.exceptions import TuneCompileError, TuneRuntimeError
from tune.iterative.asha import ASHAJudge, ASHA_STATE_FILE, RungHeap
from tune.iterative.sha import _NonIterativeObjectiveWrapper
from tune.iterative.study import IterativeStudy
from tune.noniterative.study import NonIterativeStudy


def optimize_noniterative(
    objective: Any,
    dataset: TuneDataset,
    optimizer: Any = None,
    distributed: Optional[bool] = None,
    logger: Any = None,
    monitor: Any = None,
    stopper: Any = None,
    stop_check_interval: Any = None,
) -> StudyResult:
    _objective = parse_noniterative_objective(objective)
    _optimizer = parse_noniterative_local_optimizer(optimizer)
    _stopper = parse_noniterative_stopper(stopper)
    _monitor = parse_monitor(monitor)
    study = NonIterativeStudy(_objective, _optimizer)
    return study.optimize(
        dataset,
        distributed=distributed,
        monitor=_monitor,
        stopper=_stopper,
        stop_check_interval=stop_check_interval,
        logger=logger,
    )


def optimize_by_sha(
    objective: Any,
    dataset: TuneDataset,
    plan: List[Tuple[float, int]],
    checkpoint_path: str = "",
    distributed: Optional[bool] = None,
    monitor: Any = None,
) -> StudyResult:
    _objective = parse_iterative_objective(objective)
    _monitor = parse_monitor(monitor)
    checkpoint_path = TUNE_OBJECT_FACTORY.get_path_or_temp(checkpoint_path)
    path = os.path.join(checkpoint_path, str(uuid4()))
    for budget, keep in plan:
        obj = _NonIterativeObjectiveWrapper(
            _objective, checkpoint_path=path, budget=budget
        )
        result = optimize_noniterative(
            obj, dataset, distributed=distributed, monitor=_monitor
        )
        dataset = result.next_tune_dataset(keep)
    return result


def optimize_by_hyperband(
    objective: Any,
    dataset: TuneDataset,
    plans: List[List[Tuple[float, int]]],
    checkpoint_path: str = "",
    distributed: Optional[bool] = None,
    monitor: Any = None,
) -> StudyResult:
    _monitor = parse_monitor(monitor)
    weights = [float(p[0][1]) for p in plans]
    datasets = dataset.split(weights, seed=0)
    result: Any = None
    for d, plan in zip(datasets, plans):
        r = optimize_by_sha(
            objective=objective,
            dataset=d,
            plan=plan,
            checkpoint_path=checkpoint_path,
            distributed=distributed,
            monitor=_monitor,
        )
        if result is None:
            result = r
        else:
            result.union_with(r)
    return result


def optimize_by_continuous_asha(
    objective: Any,
    dataset: TuneDataset,
    plan: List[Tuple[float, int]],
    checkpoint_path: str = "",
    name: str = "",
    resume: bool = False,
    always_checkpoint: bool = False,
    study_early_stop: Optional[Callable[[List[Any], List[RungHeap]], bool]] = None,
    trial_early_stop: Optional[
        Callable[[TrialReport, List[TrialReport], List[RungHeap]], bool]
    ] = None,
    monitor: Any = None,
) -> StudyResult:
    """Run continuous ASHA.

    :param name: stable experiment name. When provided, checkpoints and the
      judge state live under ``checkpoint_path/name``, so a crashed run can
      be continued with ``resume=True`` using the same name. When empty,
      a random experiment folder is created (not resumable).
    :param resume: continue a previous experiment. It requires ``name`` and
      an existing experiment folder. The original plan, checkpoint setting
      and trial identity must match, otherwise a
      :class:`~tune.exceptions.TuneRuntimeError` is raised and the old
      artifacts are left untouched.

    On resume, rungs whose training snapshot, report and promotion decision
    are all committed are skipped; partially committed rungs are safely
    recomputed. Already eliminated trials stay eliminated and no rung budget
    is granted twice.
    """
    _objective = parse_iterative_objective(objective)
    _monitor = parse_monitor(monitor)
    checkpoint_path = TUNE_OBJECT_FACTORY.get_path_or_temp(checkpoint_path)
    assert_or_throw(
        not resume or name != "",
        TuneCompileError("resume=True requires a non-empty experiment name"),
    )
    if name == "":
        name = str(uuid4())
    path = os.path.join(checkpoint_path, name)
    fs, uri = fsspec.core.url_to_fs(path)
    state_fs = DirFileSystem(path=uri, fs=fs)
    if resume:
        judge = ASHAJudge.resume(
            state_fs,
            schedule=plan,
            always_checkpoint=None,
            study_early_stop=study_early_stop,
            trial_early_stop=trial_early_stop,
            monitor=_monitor,
        )
    else:
        assert_or_throw(
            not state_fs.exists(ASHA_STATE_FILE),
            TuneRuntimeError(
                f"experiment {name} already exists under {checkpoint_path}, "
                "use resume=True to continue it"
            ),
        )
        fs.makedirs(uri, exist_ok=True)
        judge = ASHAJudge(
            schedule=plan,
            always_checkpoint=always_checkpoint,
            study_early_stop=study_early_stop,
            trial_early_stop=trial_early_stop,
            monitor=_monitor,
            state_fs=state_fs,
        )
    study = IterativeStudy(_objective, checkpoint_path=path)
    return study.optimize(dataset, judge=judge)
