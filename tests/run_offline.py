"""Run locally without opening protected Test records or writing experiment data."""
import os
import sys
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SKIP={
    "test_queue_requires_held_out_flag_for_test_and_keeps_report_isolated",
    "test_generated_queues_exist_and_cover_all_2016_records",
    "test_taxonomy_and_progress_expose_aggregates_without_test_ids",
    "test_test_endpoints_blocked_without_env_and_explicit_flag",
}


def guard(event,args):
    if event not in ("open","os.listdir","os.scandir","os.remove","os.rename","os.rmdir","sqlite3.connect"):
        return
    for raw in args[:2 if event=="os.rename" else 1]:
        if not isinstance(raw,(str,bytes)):
            continue
        path=Path(os.path.abspath(os.fsdecode(raw)))
        if not path.is_relative_to(ROOT):
            continue
        parts=path.relative_to(ROOT).as_posix().lower().split("/")
        if parts[:3] == ["experiments","phase7","pools"] and parts[-1]=="evaluation.json":
            raise PermissionError("Isolated pool")
        if parts[:4] == ["experiments","phase7","work","evaluation"]:
            raise PermissionError("Isolated pool")
        writing=event in ("os.remove","os.rename","os.rmdir","sqlite3.connect") or (
            event=="open" and args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
        if parts and parts[0]=="data" and any(
            k=="test" or k.startswith(("test.","protected_test","protected-test","synthetic_test","synthetic-test"))
            for k in parts):
            raise PermissionError("Forbidden Test access")
        if writing and parts and parts[0] in ("data","experiments","models"):
            raise PermissionError("Protected workspace write")


def cases(suite):
    for test in suite:
        if isinstance(test,unittest.TestSuite):
            yield from cases(test)
        else:
            yield test


if __name__=="__main__":
    os.environ.update(HF_HUB_OFFLINE="1",PYTHONDONTWRITEBYTECODE="1")
    sys.dont_write_bytecode=True
    sys.addaudithook(guard)
    loader=unittest.defaultTestLoader
    suite=loader.discover(str(ROOT/"tests"))
    suite.addTests(loader.loadTestsFromNames([
        "experiments."+n for n in ("phase7.test_phase7","phase6.test_phase6","phase5.test_phase5",
                                  "phase4.test_phase4","phase3.test_phase3","backbone_audit.test_audit",
                                  "marbert_weak.test_experiment")]))
    for test in cases(suite):
        name=test._testMethodName
        if name in SKIP:
            setattr(test,name,unittest.skip("Requires actual protected records")(getattr(test,name)))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(not result.wasSuccessful())
