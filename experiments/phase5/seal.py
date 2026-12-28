"""Record and recheck Phase 5 hashes without writing outside this experiment."""
import sys
import platform
from datetime import datetime,timezone
from importlib.metadata import version
from experiments.marbert_weak.reproduce import WHEEL,SHA256
from experiments.backbone_audit.common import REFERENCE
from .data import HERE,MARK,ARTIFACT,directory,read,save,digest,verify,require,ARMS


def seal(run):
    verify()
    lock = run/"fingerprints.json"
    if lock.exists():
        for name,h in read(lock)["files"].items():
            path = (HERE/name).resolve()
            require(path.is_relative_to(HERE) and digest(path)==h,"Changed "+name)
        print(MARK,"Verified prior files and",len(read(lock)["files"]),"sealed Phase 5 files")
        return
    prior = read(HERE/"prior.json")["files"]
    reference = read(REFERENCE/"manifest.json")
    val = read(run/"validation.json")
    decision = read(run/"decision.json")
    for k in ARMS:
        require(digest(run/k/ARTIFACT)==val["weights"][k]==decision["weights"][k],"Weight drift")
    require(decision["evidence"]=={n:digest(run/n) for n in decision["evidence"]},"Decision data drift")
    require(all(digest(HERE/n)==h for n,h in read(run/"design.json")["sources"].items()),"Design drift")
    require(digest(HERE/"train.py")==val["conditions"]["train_script_sha256"],"Training script drift")
    save(run/"manifest.json",run=run.name,created=datetime.now(timezone.utc).isoformat(),
         conditions=val["conditions"],design=read(run/"design.json"),checkpoint_sha256=val["weights"],
         previous_sha256={n:h for n,h in prior.items() if n.endswith(".safetensors")},
         verified_previous_files=len(prior),previous_lock=digest(HERE/"prior.json"),
         packages={n:version(n) for n in ("numpy","transformers","safetensors","tokenizers","huggingface-hub","torch")},
         wheel=WHEEL,wheel_sha256=SHA256,python=sys.version,system=platform.platform(),
         pretrained_sha256=reference["base_files"],development_input_sha256=reference["source_files"],
         determinism=True,precision="CUDA bf16 autocast",optimizer="AdamW foreach=False",
         weight_decay=.01,clip=1,projection_seed=505,epoch_seed="4200 + epoch",primary="segment",
         decision_sha256=digest(run/"decision.json"),emotion_calibration="blocked",production_eligible=False)
    files = [p for p in HERE.iterdir() if p.is_file()] + [p for p in run.rglob("*") if p.is_file()]
    save(lock,files={p.relative_to(HERE).as_posix():digest(p) for p in sorted(files)})
    print(MARK,"Sealed",len(files),"files",digest(lock))


if __name__=="__main__":
    seal(directory(sys.argv[1]))
