from typing import Any, Dict, Iterable

import fsspec
import pytest
from fsspec.implementations.dirfs import DirFileSystem
from fugue import FugueWorkflow
from pytest import raises

from tune import Grid, Space, optimize_by_continuous_asha
from tune.concepts.checkpoint import Checkpoint
from tune.concepts.dataset import TuneDatasetBuilder
from tune.concepts.flow import Monitor, Trial, TrialReport
from tune.constants import TUNE_REPORT_METRIC
from tune.exceptions import TuneRuntimeError
from tune.iterative.asha import ASHAJudge, ASHA_STATE_FILE
from tune.iterative.objective import IterativeObjectiveFunc

PLAN = [[1.0, 3], [1.0, 2], [1.0, 1], [1.0, 1]]


class CountingObjective(IterativeObjectiveFunc):
    iterations = 0

    def __init__(self):
        super().__init__()
        self._it = 0
        self._all = [
            [9, 3, 1, 1],
            [8, 6, 5, 5],
            [8, 5, 4, 3],
            [7, 4, 3, 4],
        ]

    def save_checkpoint(self, fs):
        with fs.open("x", "w") as f:
            f.write(str(self._it))

    def load_checkpoint(self, fs):
        with fs.open("x", "r") as f:
            self._it = int(f.read())

    def run_single_iteration(self):
        CountingObjective.iterations += 1
        trial = self.current_trial
        metric = self._all[trial.params.simple_value["a"]][self._it]
        self._it += 1
        return TrialReport(trial, metric=metric)

    def copy(self):
        return CountingObjective()


class EventMonitor(Monitor):
    def __init__(self):
        self.reports = 0
        self.decisions = 0

    def on_report(self, report: TrialReport) -> None:
        self.reports += 1

    def on_judge(self, decision) -> None:
        self.decisions += 1


def _state_fs(path: str) -> DirFileSystem:
    fs, uri = fsspec.core.url_to_fs(path)
    return DirFileSystem(path=uri, fs=fs)


def _run(tmpdir, name, resume=False, monitor=None, plan=None, grid=(0, 1, 2, 3)):
    space = Space(a=Grid(*grid))
    dag = FugueWorkflow()
    dataset = TuneDatasetBuilder(space, str(tmpdir)).build(dag, shuffle=False)
    res = optimize_by_continuous_asha(
        CountingObjective(),
        dataset,
        plan=plan or PLAN,
        checkpoint_path=str(tmpdir),
        name=name,
        resume=resume,
        always_checkpoint=True,
        monitor=monitor,
    )

    def collect(df: Iterable[Dict[str, Any]]) -> None:
        for _ in df:
            pass

    res.result().output(collect)
    dag.run()


def test_judge_state_roundtrip_and_idempotent_replay(tmpdir):
    fs = _state_fs(str(tmpdir))
    judge = ASHAJudge(schedule=[(1.0, 2), (2.0, 1)], state_fs=fs)
    for tid in ("a", "b", "c"):
        judge.register_trial(Trial(tid, {}))
    d = judge.judge(_rp("a", 0.5, 0))
    assert d.budget == 2.0
    d = judge.judge(_rp("b", 0.6, 0))
    assert d.budget == 2.0
    d = judge.judge(_rp("a", 0.4, 1))
    assert d.should_stop
    # b is eliminated when the rung 0 heap fills
    d = judge.judge(_rp("c", 0.2, 0))
    assert d.should_stop

    restored = ASHAJudge.resume(fs)
    assert restored.schedule == [(1.0, 2), (2.0, 1)]
    # replaying a committed rung returns the same decision, no new budget
    replayed = restored.judge(_rp("a", 0.4, 1))
    assert replayed.should_stop
    replayed0 = restored.judge(_rp("b", 0.6, 0))
    assert replayed0.budget == 2.0
    # a registered but eliminated trial stays rejected without retraining
    restored.register_trial(Trial("c", {}))
    assert not restored.can_accept(Trial("c", {}))
    # an unknown trial is a foreign identity and rejected outright
    with raises(TuneRuntimeError):
        restored.register_trial(Trial("zzz", {}))
    with raises(TuneRuntimeError):
        restored.can_accept(Trial("zzz", {}))
    # surviving trials are still accepted once registered
    restored.register_trial(Trial("a", {}))
    restored.register_trial(Trial("b", {}))
    assert restored.can_accept(Trial("a", {}))
    # b's committed rung-0 decision promoted it, so rung-1 budget is reissued
    assert restored.get_budget(Trial("b", {}), 1) == 2.0
    assert restored.get_budget(Trial("a", {}), 0) == 1.0
    # the eliminated trial never got a promotion decision: no higher budget
    assert restored.get_budget(Trial("c", {}), 1) == 0.0


def test_judge_resume_rejects_plan_and_checkpoint_mismatch(tmpdir):
    fs = _state_fs(str(tmpdir))
    ASHAJudge(
        schedule=[(1.0, 2), (2.0, 1)], always_checkpoint=True, state_fs=fs
    )
    with raises(TuneRuntimeError):
        ASHAJudge(
            schedule=[(1.0, 3), (2.0, 1)],
            always_checkpoint=True,
            state_fs=fs,
        )
    with raises(TuneRuntimeError):
        ASHAJudge(
            schedule=[(1.0, 2), (2.0, 1)],
            always_checkpoint=False,
            state_fs=fs,
        )


def test_judge_resume_requires_state(tmpdir):
    fs = _state_fs(str(tmpdir))
    with raises(TuneRuntimeError):
        ASHAJudge.resume(fs)


def test_corrupted_state_is_rejected(tmpdir):
    fs = _state_fs(str(tmpdir))
    with fs.open(ASHA_STATE_FILE, "wb") as f:
        f.write(b"not a pickle")
    with raises(TuneRuntimeError):
        ASHAJudge.resume(fs)


def test_full_resume_skips_all_committed_rungs(tmpdir):
    CountingObjective.iterations = 0
    _run(tmpdir, "exp")
    fresh = CountingObjective.iterations
    assert fresh > 0

    monitor = EventMonitor()
    CountingObjective.iterations = 0
    _run(tmpdir, "exp", resume=True, monitor=monitor)
    # nothing committed is recomputed and replay fires no judge events
    assert CountingObjective.iterations == 0
    assert monitor.reports == 0
    assert monitor.decisions == 0

    # resuming again stays a no-op (state stays consistent)
    _run(tmpdir, "exp", resume=True)
    assert CountingObjective.iterations == 0


def test_resume_recomputes_uncommitted_rung(tmpdir):
    class CrashObjective(CountingObjective):
        # crash while training trial a's rung 1: the rung 0 checkpoint and
        # its promotion decision are committed, rung 1 never finishes
        crash_trial_prefix = None
        crash_rung = None

        def run_single_rung(self, budget):
            trial = self.current_trial
            if (
                self.crash_rung is not None
                and self.rung == self.crash_rung
                and trial.trial_id.startswith(self.crash_trial_prefix)
            ):
                raise RuntimeError("simulated process exit")
            return super().run_single_rung(budget)

        def copy(self):
            other = CrashObjective()
            other.crash_trial_prefix = self.crash_trial_prefix
            other.crash_rung = self.crash_rung
            return other

    def run_with(objective, name, resume=False):
        space = Space(a=Grid(0, 1, 2, 3))
        dag = FugueWorkflow()
        dataset = TuneDatasetBuilder(space, str(tmpdir)).build(dag, shuffle=False)
        res = optimize_by_continuous_asha(
            objective,
            dataset,
            plan=PLAN,
            checkpoint_path=str(tmpdir),
            name=name,
            resume=resume,
            always_checkpoint=True,
        )
        dag.run()
        return res

    # find the trial id that gets promoted first (a=0 in shuffle=False order)
    target_tid = _trial_id_for_param(tmpdir, 0)

    crash_obj = CrashObjective()
    crash_obj.crash_trial_prefix = target_tid[:8]
    crash_obj.crash_rung = 1
    with pytest.raises(Exception):
        run_with(crash_obj, "crash")

    # verify the rung 0 checkpoint exists but rung 1 does not
    exp_path = str(tmpdir) + "/crash"
    ck = _trial_checkpoint(exp_path, target_tid)
    assert ck.latest_rung == 0

    # resume: rung 0 (snapshot + report + decision all committed) is skipped,
    # rung 1 is safely recomputed because its training never committed
    CountingObjective.iterations = 0
    run_with(CountingObjective(), "crash", resume=True)
    resumed_iterations = CountingObjective.iterations
    assert resumed_iterations > 0
    # the recomputed rung 1 and later rungs of the crashed trial are redone,
    # but its rung 0 is never trained again
    ck_after = _trial_checkpoint(exp_path, target_tid)
    assert ck_after.latest_rung >= 1

    # final state must be complete and a second resume does nothing
    monitor = EventMonitor()
    CountingObjective.iterations = 0
    _run(tmpdir, "crash", resume=True, monitor=monitor)
    assert CountingObjective.iterations == 0
    assert monitor.reports == 0


def test_resume_keeps_elimination_and_results(tmpdir):
    _run(tmpdir, "exp")
    exp_path = str(tmpdir) + "/exp"
    fs = _state_fs(exp_path)
    judge = ASHAJudge.resume(fs)

    # at least one trial was eliminated during the original experiment
    known, accepted = set(), set()
    for partition in judge._data.values():
        known.update(partition._known_ids)
        accepted.update(partition._accepted_ids)
    assert len(known) == 4
    assert len(accepted) < len(known)

    # final results from the resumed run are still produced
    def assert_metric(df: Iterable[Dict[str, Any]], metric: float, ct: int) -> None:
        n = 0
        for row in df:
            assert row[TUNE_REPORT_METRIC] == metric
            n += 1
        assert n == ct

    space = Space(a=Grid(0, 1, 2, 3))
    dag = FugueWorkflow()
    dataset = TuneDatasetBuilder(space, str(tmpdir)).build(dag, shuffle=False)
    res = optimize_by_continuous_asha(
        CountingObjective(),
        dataset,
        plan=PLAN,
        checkpoint_path=str(tmpdir),
        name="exp",
        resume=True,
        always_checkpoint=True,
    )
    res.result(1).output(assert_metric, dict(metric=1.0, ct=1))
    dag.run()


def test_fresh_run_with_existing_name_is_rejected(tmpdir):
    _run(tmpdir, "exp")
    with raises(TuneRuntimeError):
        _run(tmpdir, "exp", resume=False)
    # old artifacts are still intact
    assert _state_fs(str(tmpdir) + "/exp").exists(ASHA_STATE_FILE)


def test_resume_requires_name(tmpdir):
    from tune.exceptions import TuneCompileError

    space = Space(a=Grid(0, 1, 2, 3))
    dag = FugueWorkflow()
    dataset = TuneDatasetBuilder(space, str(tmpdir)).build(dag, shuffle=False)
    with raises(TuneCompileError):
        optimize_by_continuous_asha(
            CountingObjective(),
            dataset,
            plan=PLAN,
            checkpoint_path=str(tmpdir),
            name="",
            resume=True,
            always_checkpoint=True,
        )


def test_foreign_trial_identity_rejected_on_resume(tmpdir):
    _run(tmpdir, "exp")
    # a different space produces different trial ids
    with raises(TuneRuntimeError):
        _run(tmpdir, "exp", resume=True, grid=(4, 5, 6, 7))
    # old artifacts untouched
    assert _state_fs(str(tmpdir) + "/exp").exists(ASHA_STATE_FILE)


def test_judge_resume_budget_paths(tmpdir):
    """The objective asking to train a rung is promotion-guarded on resume,
    while the judge writing a freshly computed promotion decision is not."""
    fs = _state_fs(str(tmpdir))
    judge = ASHAJudge(
        schedule=[(1.0, 3), (1.0, 2), (1.0, 1)],
        always_checkpoint=True,
        state_fs=fs,
    )
    judge.register_trial(Trial("a", {}))
    judge.judge(_rp("a", 0.5, 0))  # promoted, decision stores rung-1 budget

    restored = ASHAJudge.resume(fs)
    restored.register_trial(Trial("a", {}))
    # objective path: rung 1 was promoted, so its training budget is granted
    assert restored.get_budget(Trial("a", {}), 1) == 1.0
    # objective path: rung 2 was never reached, no budget may be granted
    assert restored.get_budget(Trial("a", {}), 2) == 0.0
    # judge internal path while deciding a newly trained rung still works
    decision = restored.judge(_rp("a", 0.4, 1))
    assert decision.budget == 1.0
    # and that decision is now the persisted backing for rung 2
    assert restored.get_budget(Trial("a", {}), 2) == 1.0


def test_judge_multi_partition_state_isolation(tmpdir):
    fs = _state_fs(str(tmpdir))
    judge = ASHAJudge(schedule=[(1.0, 2), (2.0, 1)], state_fs=fs)
    # two partitions identified by different keys, each with its own rungs
    judge.register_trial(Trial("a1", {}, keys=["k1"]))
    judge.register_trial(Trial("a2", {}, keys=["k1"]))
    judge.register_trial(Trial("b1", {}, keys=["k2"]))
    judge.judge(_rp("a1", 0.5, 0, keys=["k1"]))
    judge.judge(_rp("a2", 0.6, 0, keys=["k1"]))
    judge.judge(_rp("b1", 0.2, 0, keys=["k2"]))

    restored = ASHAJudge.resume(fs)
    assert len(restored._data) == 2
    for partition in restored._data.values():
        assert partition._resumed
    # each partition keeps its own trial identity
    restored.register_trial(Trial("a1", {}, keys=["k1"]))
    restored.register_trial(Trial("b1", {}, keys=["k2"]))
    assert restored.can_accept(Trial("a1", {}, keys=["k1"]))
    assert restored.can_accept(Trial("b1", {}, keys=["k2"]))
    # a trial from one partition key is foreign to the other
    with raises(TuneRuntimeError):
        restored.register_trial(Trial("a1", {}, keys=["k9"]))


def test_checkpoint_get_by_rung(tmpdir):
    fs = DirFileSystem(str(tmpdir))
    obj = CountingObjective()
    trial = Trial("t1", {})
    obj._current_trial = trial
    checkpoint = Checkpoint(DirFileSystem(path="t1", fs=fs))
    fs.makedirs("t1", exist_ok=True)
    for rung in range(3):
        with checkpoint.create() as folder:
            with folder.open("__RUNG__", "w") as f:
                f.write(str(rung))
    assert checkpoint.latest_rung == 2
    assert checkpoint.get_by_rung(0) is not None
    assert checkpoint.get_by_rung(2) is not None
    assert checkpoint.get_by_rung(5) is None


def _rp(tid, metric, rung=0, keys=None):
    t = Trial(tid, {}, keys=keys or [])
    return TrialReport(t, metric=metric, rung=rung)


def _trial_id_for_param(tmpdir, a):
    from triad import to_uuid

    template = next(iter(Space(a=Grid(a))))
    return to_uuid([], template)


def _trial_checkpoint(exp_path: str, trial_id: str) -> Checkpoint:
    fs, uri = fsspec.core.url_to_fs(exp_path)
    return Checkpoint(DirFileSystem(path=trial_id, fs=DirFileSystem(path=uri, fs=fs)))
