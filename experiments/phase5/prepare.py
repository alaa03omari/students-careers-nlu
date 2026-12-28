"""Guard split boundaries before any training. Persist only aggregate information."""
from datetime import datetime,timezone
from .data import HERE,MARK,partition,project,audit,describe,verify,save,directory,PREFIX,digest,ARMS


if __name__=="__main__":
    verify()
    rows = project()
    val = partition("validation")
    checks = audit(rows,val)
    run = directory(PREFIX+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    run.mkdir(parents=True,exist_ok=False)
    save(run/"design.json",factors=ARMS,train=describe(rows),validation=describe(val),checks=checks,
         sources={n:digest(HERE/n) for n in ("training.values","protocol.md","data.py","prior.json","prepare.py")},
         production_eligible=False,emotion_calibration="blocked")
    print(MARK,run.name,checks,flush=True)
