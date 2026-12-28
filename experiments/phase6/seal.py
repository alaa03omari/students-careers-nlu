"""Verify the historical inventory again and bind the new evidence."""
import sys
from datetime import datetime,timezone
from importlib.metadata import version
from .common import *


def seal():
    prior=historical()
    require(prior=={k:v for k,v in read(HERE/"prior.json").items() if k!="designation"},"History drift")
    lock=HERE/"fingerprints.json"
    if lock.exists():
        for n,h in read(lock)["files"].items():
            p=(HERE/n).resolve()
            require(p.is_relative_to(HERE) and digest(p)==h,n)
        print(MARK,"Verified",len(read(lock)["files"]),"Phase 6 files and all prior locks")
        return
    audit=read(HERE/"overlap.json")
    plan=read(HERE/"intervention_lock.json")
    require(plan["prescription"]==digest(HERE/"interventions.md") and plan["script"]==digest(HERE/"intervene.py")
            and plan["baseline"]==digest(HERE/"diagnosis.json"),"Intervention drift")
    require(audit["provenance_sha"]==digest(HERE/"provenance.jsonl") and audit["prior"]==digest(HERE/"prior.json")
            and audit["protocol"]==digest(HERE/"protocol.md"),"Input drift")
    reference=read(REF/"manifest.json")
    runs={}
    for seed in SEEDS:
        for arm in ARMS:
            folder=weights(seed,arm)
            cfg=read(folder/"manifest.json")
            cache=HERE/"cache"/str(seed)/arm
            result=read(cache/"result.json")
            require(result["config"]==cfg and result["script"]==digest(HERE/"evaluate.py") and
                    result["sha256"]==digest(folder/ARTIFACT) and result["emissions"]==digest(cache/"emissions.npz"),
                    "Changed cell")
            require(cfg["train_script_sha256"]==digest((P5 if seed==42 else HERE)/"train.py"),"Trainer drift")
            runs[f"{arm}-{seed}"]=dict(source=folder.relative_to(ROOT).as_posix(),reused=seed==42,
                   checkpoint=result["sha256"],config=digest(folder/"manifest.json"),
                   initialization=cfg["common_init_sha256"],permutations=[t["permutation"] for t in logs(seed,arm)],
                   view_hashes=cfg["view_hashes"])
    for name in ["REPORT.md","TABLES.md","tests.log","diagnosis.json","ERRORS.md","summary.json","interventions.md","tradeoffs.json"]:
        require((HERE/name).is_file(),name)
    require((HERE/"tests.log").read_text("utf8").strip().endswith("OK"),"Test failure")
    meta={n:reference[n] for n in ("wheel","wheel_sha256","pretrained_sha256","development_input_sha256",
                                  "determinism","precision","optimizer","weight_decay","clip","projection_seed","epoch_seed")}
    save(HERE/"manifest.json",created=datetime.now(timezone.utc).isoformat(),**meta,seeds=SEEDS,
         python=sys.version,packages={n:version(n) for n in reference["packages"]},
         cells=runs,phase5_lock=LOCK,prior_count=len(prior["files"]),qwen_files=len(prior["qwen_ollama"]),
         discovery="302 original development records, weak labels only",independent_evidence=False,
         conditions=read(REF/"design.json"),primary="segment",variants=read(HERE/"summary.json")["parents"],
         experiment_protocol=digest(HERE/"protocol.md"),interventions=digest(HERE/"interventions.md"),
         protected_partition_access=False,production_eligible=False,emotion_calibration="blocked")
    files={p.relative_to(HERE).as_posix():digest(p) for p in sorted(HERE.rglob("*"))
           if p.is_file() and ".runtime" not in p.parts and "__pycache__" not in p.parts and p!=lock}
    save(lock,files=files)
    print(MARK,"Verified history and sealed",len(files),"files",digest(lock))


if __name__=="__main__":
    seal()
