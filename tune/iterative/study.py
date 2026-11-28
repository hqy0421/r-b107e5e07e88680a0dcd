from typing import Any, Callable, Dict, Iterable

import fsspec
from fsspec.implementations.dirfs import DirFileSystem

from tune.concepts.dataset import StudyResult, TuneDataset, _get_trials_from_row
from tune.concepts.flow import RemoteTrialJudge, TrialCallback, TrialJudge
from tune.constants import TUNE_REPORT_ADD_SCHEMA
from tune.iterative.objective import IterativeObjectiveFunc


class IterativeStudy:
    def __init__(self, objective: IterativeObjectiveFunc, checkpoint_path: str):
        self._objective = objective
        self._checkpoint_path = checkpoint_path

    def optimize(self, dataset: TuneDataset, judge: TrialJudge) -> StudyResult:
        callback = TrialCallback(judge)

        # Register every trial before any training. On a resumed judge this
        # rejects trials that don't belong to the original experiment and
        # the persisted boundary makes registration run at most once.
        registered = (
            dataset.data.per_row()
            .transform(
                self._register_trials,
                schema="*",
                callback=callback.entrypoint,
            )
            .persist()
        )

        res = registered.per_row().transform(
            self._compute,
            schema=f"*,{TUNE_REPORT_ADD_SCHEMA}",
            callback=callback.entrypoint,
        )

        return StudyResult(dataset=dataset, result=res)

    def _register_trials(
        self,
        df: Iterable[Dict[str, Any]],
        entrypoint: Callable[[str, Dict[str, Any]], Any],
    ) -> Iterable[Dict[str, Any]]:
        rjudge = RemoteTrialJudge(entrypoint)
        for row in df:
            for trial in _get_trials_from_row(row, with_dfs=False):
                rjudge.register_trial(trial)
            yield row

    def _compute(
        self,
        df: Iterable[Dict[str, Any]],
        entrypoint: Callable[[str, Dict[str, Any]], Any],
    ) -> Iterable[Dict[str, Any]]:
        fs, uri = fsspec.core.url_to_fs(self._checkpoint_path)
        fs.makedirs(uri, exist_ok=True)
        ck_fs = DirFileSystem(path=uri, fs=fs)
        for row in df:
            for trial in _get_trials_from_row(row):
                rjudge = RemoteTrialJudge(entrypoint)
                self._objective.copy().run(trial, rjudge, ck_fs)
                if rjudge.report is not None:
                    yield rjudge.report.fill_dict(dict(row))
                else:
                    # resumed trial whose committed rungs were all skipped:
                    # rebuild its result from the persisted history so the
                    # final study result keeps every original candidate
                    last_report = rjudge.get_last_report(trial)
                    if last_report is not None:
                        yield last_report.fill_dict(dict(row))
