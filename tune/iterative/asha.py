import uuid
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

import cloudpickle
from fsspec.implementations.dirfs import DirFileSystem
from triad import SerializableRLock, assert_or_throw, to_uuid
from tune.concepts.flow import (
    Monitor,
    Trial,
    TrialDecision,
    TrialJudge,
    TrialReport,
    TrialReportHeap,
)
from tune.exceptions import TuneRuntimeError

ASHA_STATE_VERSION = 1
ASHA_STATE_FILE = "state.pkl"


def save_asha_state(fs: DirFileSystem, state: Dict[str, Any]) -> None:
    """Atomically persist the judge state so a partially written file can
    never be picked up by a resumed run."""
    tmp_name = f"{ASHA_STATE_FILE}.{uuid.uuid4().hex}.tmp"
    with fs.open(tmp_name, "wb") as f:
        cloudpickle.dump(state, f)
    fs.mv(tmp_name, ASHA_STATE_FILE, overwrite=True)


def load_asha_state(fs: DirFileSystem) -> Optional[Dict[str, Any]]:
    if not fs.exists(ASHA_STATE_FILE):
        return None
    try:
        with fs.open(ASHA_STATE_FILE, "rb") as f:
            state = cloudpickle.load(f)
    except Exception as e:  # pragma: no cover
        raise TuneRuntimeError(f"failed to load ASHA state from {fs}") from e
    assert_or_throw(
        isinstance(state, dict)
        and state.get("version") == ASHA_STATE_VERSION
        and "schedule" in state
        and "partitions" in state,
        TuneRuntimeError(f"invalid ASHA state file on {fs}"),
    )
    return state


class RungHeap:
    def __init__(self, n: int):
        self._lock = SerializableRLock()
        self._n = n
        self._heap = TrialReportHeap(min_heap=False)
        self._bests: List[float] = []

    def __len__(self) -> int:
        with self._lock:
            return len(self._heap)

    @property
    def capacity(self) -> int:
        return self._n

    @property
    def best(self) -> float:
        with self._lock:
            return self._bests[-1] if len(self._bests) > 0 else float("nan")

    @property
    def bests(self) -> List[float]:
        with self._lock:
            return self._bests

    @property
    def full(self) -> bool:
        with self._lock:
            return self.capacity <= len(self)

    def __contains__(self, tid: str) -> bool:
        with self._lock:
            return tid in self._heap

    def values(self) -> Iterable[TrialReport]:
        return self._heap.values()

    def push(self, report: TrialReport) -> bool:
        with self._lock:
            if len(self) == 0:
                best = report.sort_metric
            else:
                best = min(self.best, report.sort_metric)
            self._heap.push(report)
            self._bests.append(best)
            return (
                len(self._heap) <= self._n
                or self._heap.pop().trial_id != report.trial_id
            )


class _PerTrial:
    def __init__(self, parent: "_PerPartition") -> None:
        self._history: List[TrialReport] = []
        self._parent = parent
        self._active = True
        # rung -> the decision that was committed for that rung
        self._decisions: Dict[int, TrialDecision] = {}

    @property
    def latest_judged_rung(self) -> int:
        if len(self._decisions) == 0:
            return -1
        return max(self._decisions)

    def can_promote(self, report: TrialReport) -> Tuple[bool, str]:
        reasons: List[str] = []
        if self._active:
            can_accept = self._parent.can_accept(report.trial)
            early_stop = self._parent._parent._trial_early_stop(
                report, self._history, self._parent._rungs
            )
            self._active = can_accept and not early_stop
            if not can_accept:
                reasons.append("can't accept new")
            if early_stop:
                reasons.append("trial early stop")
        if self._active:
            self._history.append(report)
            can_push = self._parent._rungs[report.rung].push(report)
            if not can_push:
                # data = sorted(
                #     (x for x in self._parent._rungs[report.rung].values()),
                #     key=lambda x: x["sort_metric"],
                # )
                # reasons.append("not best: " + json.dumps(data))
                reasons.append("not best")
            return can_push, ", ".join(reasons)
        return False, ", ".join(reasons)

    def judge(self, report: TrialReport) -> TrialDecision:
        if report.rung >= len(self._parent._parent.schedule) - 1:
            self._history.append(report)
            self._parent._rungs[report.rung].push(report)
            decision = TrialDecision(
                report, budget=0, should_checkpoint=True, reason="last"
            )
        else:
            promote, reason = self.can_promote(report)
            if not promote:
                decision = TrialDecision(
                    report, budget=0, should_checkpoint=True, reason=reason
                )
            else:
                next_budget = self._parent.get_budget(
                    report.trial, report.rung + 1, check_promotion=False
                )
                decision = TrialDecision(
                    report,
                    budget=next_budget,
                    should_checkpoint=next_budget <= 0
                    or self._parent._parent.always_checkpoint,
                    reason="" if next_budget > 0 else "budget==0",
                )
        self._decisions[report.rung] = decision
        return decision


class _PerPartition:
    def __init__(self, parent: "ASHAJudge", keys: List[Any]):
        self._keys = keys
        self._data: Dict[str, _PerTrial] = {}
        self._lock = SerializableRLock()
        self._parent = parent
        self._rungs: List[RungHeap] = [RungHeap(x[1]) for x in self._parent.schedule]
        self._active = True
        self._accepted_ids: Set[str] = set()
        # every trial id ever announced to this partition, this is the
        # experiment identity used to reject foreign resumes
        self._known_ids: Set[str] = set()
        # restored partitions only fund rungs backed by a committed promotion
        self._resumed = False

    def can_accept(self, trial: Trial) -> bool:
        with self._lock:
            if self._active:
                self._active = not self._parent._study_early_stop(
                    self._keys, self._rungs
                )
                if self._active:
                    self._accepted_ids.add(trial.trial_id)
                    return True
            # if not active, can only accept existing trials
            return trial.trial_id in self._accepted_ids

    def get_budget(
        self, trial: Trial, rung: int, check_promotion: bool = True
    ) -> float:
        if rung >= len(self._parent.schedule) or not self.can_accept(trial):
            return 0.0  # pragma: no cover
        if rung == 0:
            return self._parent.schedule[0][0]
        if check_promotion and self._resumed:
            # This guards the objective path (requesting budget to actually
            # train ``rung``): a resumed trial may only enter the rung when
            # the previous rung's committed decision promoted it. The judge
            # internal path bypasses it because promotion was just validated
            # by can_promote and no training is triggered here.
            previous = self._get_judge(trial)._decisions.get(rung - 1)
            if previous is None or previous.should_stop:
                return 0.0
        return self._parent.schedule[rung][0]

    def judge(self, report: TrialReport) -> TrialDecision:
        return self._get_judge(report.trial).judge(report)

    def _get_judge(self, trial: Trial) -> _PerTrial:
        key = trial.trial_id
        with self._lock:
            if key not in self._data:
                self._data[key] = _PerTrial(self)
            return self._data[key]


class ASHAJudge(TrialJudge):
    def __init__(
        self,
        schedule: List[Tuple[float, int]],
        always_checkpoint: bool = False,
        study_early_stop: Optional[Callable[[List[Any], List[RungHeap]], bool]] = None,
        trial_early_stop: Optional[
            Callable[[TrialReport, List[TrialReport], List[RungHeap]], bool]
        ] = None,
        monitor: Optional[Monitor] = None,
        state_fs: Optional[DirFileSystem] = None,
    ):
        super().__init__(monitor=monitor)
        self._lock = SerializableRLock()
        self._data: Dict[str, _PerPartition] = {}
        self._schedule = schedule
        self._always_checkpoint = always_checkpoint
        self._study_early_stop = study_early_stop or _default_study_early_stop
        self._trial_early_stop = trial_early_stop or _default_trial_early_stop
        self._state_fs = state_fs
        self._resumed = False
        if state_fs is not None:
            state = load_asha_state(state_fs)
            if state is not None:
                self._restore_state(state)
                self._resumed = True
            else:
                self._persist()

    @classmethod
    def resume(
        cls,
        state_fs: DirFileSystem,
        schedule: Optional[List[Tuple[float, int]]] = None,
        always_checkpoint: Optional[bool] = None,
        study_early_stop: Optional[
            Callable[[List[Any], List[RungHeap]], bool]
        ] = None,
        trial_early_stop: Optional[
            Callable[[TrialReport, List[TrialReport], List[RungHeap]], bool]
        ] = None,
        monitor: Optional[Monitor] = None,
    ) -> "ASHAJudge":
        """Create a judge continuing a previous experiment.

        The scheduling decisions stored under ``state_fs`` are replayed, so
        trials already eliminated will not receive another rung budget.
        A :class:`~tune.exceptions.TuneRuntimeError` is raised (without
        touching the old artifacts) when the persisted plan or checkpoint
        configuration does not match.
        """
        state = load_asha_state(state_fs)
        assert_or_throw(
            state is not None,
            TuneRuntimeError(f"no ASHA state found under {state_fs}"),
        )
        if schedule is None:
            schedule = state["schedule"]
        return cls(
            schedule=schedule,
            always_checkpoint=(
                state["always_checkpoint"]
                if always_checkpoint is None
                else always_checkpoint
            ),
            study_early_stop=study_early_stop,
            trial_early_stop=trial_early_stop,
            monitor=monitor,
            state_fs=state_fs,
        )

    @property
    def schedule(self) -> List[Tuple[float, int]]:
        return self._schedule

    @property
    def always_checkpoint(self) -> bool:
        return self._always_checkpoint

    @property
    def resumed(self) -> bool:
        """Whether this judge was restored from a previous experiment"""
        return self._resumed

    def register_trial(self, trial: Trial) -> None:
        """Announce a trial before any training happens.

        On resume, trials unknown to the persisted experiment are rejected,
        so the original plan and trial identity are preserved.
        """
        with self._lock:
            partition = self._get_judge(trial)
            if self._resumed and trial.trial_id not in partition._known_ids:
                raise TuneRuntimeError(
                    f"trial {trial.trial_id} does not belong to the original "
                    "ASHA experiment, resume is rejected"
                )
            if trial.trial_id not in partition._known_ids:
                partition._known_ids.add(trial.trial_id)
                self._persist()

    def can_accept(self, trial: Trial) -> bool:
        with self._lock:
            partition = self._get_judge(trial)
            if self._resumed and trial.trial_id not in partition._known_ids:
                raise TuneRuntimeError(
                    f"trial {trial.trial_id} does not belong to the original "
                    "ASHA experiment, resume is rejected"
                )
            accepted = partition.can_accept(trial)
            self._persist()
            return accepted

    def get_budget(self, trial: Trial, rung: int) -> float:
        with self._lock:
            budget = self._get_judge(trial).get_budget(trial, rung)
            self.monitor.on_get_budget(trial, rung, budget)
            self._persist()
            return budget

    def judge(self, report: TrialReport) -> TrialDecision:
        with self._lock:
            per_trial = self._get_judge(report.trial)._get_judge(report.trial)
            existing = per_trial._decisions.get(report.rung)
            if existing is not None:
                # idempotent replay: a committed rung must never get a second
                # training budget or a second promotion decision
                return existing
            self.monitor.on_report(report)
            decision = self._get_judge(report.trial).judge(report)
            self.monitor.on_judge(decision)
            self._persist()
            return decision

    def get_latest_judged_rung(self, trial: Trial) -> int:
        """The highest rung whose decision was fully committed for ``trial``"""
        with self._lock:
            return self._get_judge(trial)._get_judge(trial).latest_judged_rung

    def get_last_report(self, trial: Trial) -> Optional[TrialReport]:
        """The last report committed for ``trial`` in a previous run, None
        when the trial has no persisted history. Used to rebuild the study
        result for rungs that are skipped on resume."""
        with self._lock:
            partition = self._get_judge(trial)
            per_trial = partition._data.get(trial.trial_id)
            if per_trial is None or len(per_trial._history) == 0:
                return None
            return per_trial._history[-1]

    def _get_judge(self, trial: Trial) -> _PerPartition:
        key = to_uuid(trial.keys)
        with self._lock:
            if key not in self._data:
                self._data[key] = _PerPartition(self, trial.keys)
            return self._data[key]

    def _persist(self) -> None:
        if self._state_fs is None:
            return
        partitions: List[Dict[str, Any]] = []
        for key, partition in self._data.items():
            trials: List[Dict[str, Any]] = []
            for tid, per_trial in partition._data.items():
                trials.append(
                    dict(
                        trial_id=tid,
                        active=per_trial._active,
                        history=list(per_trial._history),
                        decisions=dict(per_trial._decisions),
                    )
                )
            rungs: List[Dict[str, Any]] = []
            for rung in partition._rungs:
                rungs.append(
                    dict(
                        capacity=rung.capacity,
                        reports=list(rung.values()),
                        bests=list(rung.bests),
                    )
                )
            partitions.append(
                dict(
                    key=key,
                    keys=list(partition._keys),
                    active=partition._active,
                    accepted_ids=set(partition._accepted_ids),
                    known_ids=set(partition._known_ids),
                    rungs=rungs,
                    trials=trials,
                )
            )
        save_asha_state(
            self._state_fs,
            dict(
                version=ASHA_STATE_VERSION,
                schedule=list(self._schedule),
                always_checkpoint=self._always_checkpoint,
                partitions=partitions,
            ),
        )

    def _restore_state(self, state: Dict[str, Any]) -> None:
        assert_or_throw(
            state["schedule"] == list(self._schedule),
            TuneRuntimeError(
                f"plan mismatch: expected {self._schedule}, "
                f"found {state['schedule']} in the original ASHA experiment"
            ),
        )
        assert_or_throw(
            state["always_checkpoint"] == self._always_checkpoint,
            TuneRuntimeError(
                "always_checkpoint mismatch with the original ASHA experiment"
            ),
        )
        self._data = {}
        for pdata in state["partitions"]:
            assert_or_throw(
                pdata["key"] == to_uuid(pdata["keys"]),
                TuneRuntimeError("corrupted ASHA state: partition key mismatch"),
            )
            partition = _PerPartition(self, pdata["keys"])
            partition._resumed = True
            partition._active = pdata["active"]
            partition._accepted_ids = set(pdata["accepted_ids"])
            partition._known_ids = set(pdata["known_ids"])
            for rdata, rung in zip(pdata["rungs"], partition._rungs):
                assert_or_throw(
                    rdata["capacity"] == rung.capacity,
                    TuneRuntimeError("corrupted ASHA state: rung capacity mismatch"),
                )
                # reconstruct the heap from surviving reports...
                for report in rdata["reports"]:
                    rung._heap.push(report)
                # ...while bests are restored as-is: they record every push,
                # including reports that were later popped from the heap
                rung._bests = list(rdata["bests"])
            for tdata in pdata["trials"]:
                per_trial = _PerTrial(partition)
                per_trial._active = tdata["active"]
                per_trial._history = list(tdata["history"])
                per_trial._decisions = dict(tdata["decisions"])
                partition._data[tdata["trial_id"]] = per_trial
            self._data[pdata["key"]] = partition


def _default_study_early_stop(keys: List[Any], rungs: List["RungHeap"]) -> bool:
    return all(r.full for r in rungs)


def _default_trial_early_stop(
    report: TrialReport, reports: List[TrialReport], rungs: List[RungHeap]
) -> bool:
    return False
