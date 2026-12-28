"""Read only the fixed Phase 5 reference and development inputs."""
from pathlib import Path
import json
from experiments.phase5.data import (HERE as P5,ROOT,BASE,read,save,digest,require,ARTIFACT,
    MARK,partition,project,views,signatures,dialect_rows,SLOTS,canonical,templates,bank,audit,describe,verify)
from experiments.phase4 import context
_generate = context.modified


def _preserve_ids(data,epoch):
    for row in _generate(data,epoch):
        if row["id"].startswith("weak-") and any(s["value"].endswith((" biometrics"," informatics"))
                                                for s in row["slots"]):
            row = dict(row,id=row["id"].replace("weak-","weak5-",1))
        yield row

HERE = Path(__file__).resolve().parent
REF = P5/"runs"/"experimental_weakly_supervised_not_approved_20261228T002026Z"
SEEDS = (42,73,101,137,211)
ARMS = "ABC"
QROOT = Path.home()/".ollama/models"
LOCK = "f5e5b0720481df369607805500f69b72b7cbef6b3acbb6273c00f03dac63e333"


def weights(seed,key):
    require(seed in SEEDS and key in list(ARMS),"Unlisted cell")
    return (REF if seed==42 else HERE/"runs"/str(seed))/key


def logs(seed,key):
    return [json.loads(x) for x in (weights(seed,key)/"training.jsonl").read_text("utf8").splitlines()]


def safe_bank():
    # Local process only. Preserve the exact generator ordering before the first random draw.
    context.EN = {n:tuple(t.replace("statistics","biometrics").replace("mathematics","informatics")
                          for t in terms) for n,terms in context.EN.items()}
    context.modified = _preserve_ids


def historical():
    require(digest(REF/"fingerprints.json")==LOCK,"Phase 5 index changed")
    verify()
    files = dict(read(P5/"prior.json")["files"])
    for n,h in read(REF/"fingerprints.json")["files"].items():
        require(digest(P5/n)==h,n)
        files["experiments/phase5/"+n]=h
    files[(REF/"fingerprints.json").relative_to(ROOT).as_posix()]=LOCK
    qwen = QROOT/"manifests/registry.ollama.ai/library/qwen3.5/4b"
    meta = read(qwen)
    qhash = {qwen.relative_to(QROOT).as_posix():digest(qwen)}
    for layer in [meta["config"],*meta["layers"]]:
        n = "blobs/"+layer["digest"].replace(":","-")
        h = digest(QROOT/n)
        require("sha256:"+h==layer["digest"],"Local Qwen mismatch")
        qhash[n]=h
    return dict(files=files,qwen_ollama=qhash)
