"""Experimental / Weakly Supervised / Not Approved. Locked development sources."""
import json
from pathlib import Path
import re
from experiments.backbone_audit.common import ROOT, require, read, digest, verify as verify_inputs
from experiments.phase3.dataset import BASE, ARABERT, PREV, REFERENCE, ARTIFACT, MARK, describe
from experiments.marbert_weak.candidates import (DEV, SOURCES, sha, check_internal, vocabulary, templates,
                                                canonical, encode, SLOTS)

HERE = Path(__file__).resolve().parent
P3 = HERE.parent/"phase3/runs/experimental_weakly_supervised_not_approved_20261227T235111Z"
PREFIX = "experimental_weakly_supervised_not_approved_"


def verify():
    for name,h in read(HERE/"prior.json")["files"].items():
        require(digest(ROOT/name)==h,"Prior input changed: "+name)
    verify_inputs()


def partition(split):
    require(split in ("train","validation"),"Development partition only")
    raw = (DEV/(split+".jsonl")).read_bytes()
    require(sha(raw)==SOURCES[split],"Input changed")
    blocks = (ROOT/"src/data/careers"/(split+".txt")).read_text("utf8").strip().split("\n\n")
    families = {sha(b.encode())[:16] for b in blocks}
    rows = [check_internal(json.loads(line),split,families) for line in raw.splitlines()
            if not line.endswith(b'"status": "imported_candidate"}')]
    if split=="train":
        for line in (P3/"train_additions.jsonl").read_text("utf8").splitlines():
            r = json.loads(line)
            require(r["designation"]==MARK and r["source"]=="internal_authored_train","Bad provenance")
            rows.append(r)
    require(describe(rows)==read(P3/"manifest.json")["stats"][split],"Projection changed")
    return rows


def directory(name):
    require(re.fullmatch(PREFIX+r"\d{8}T\d{6}Z",name),"Bad directory")
    p = HERE/"runs"/name
    require(p.resolve().parent==(HERE/"runs").resolve(),"Unexpected path")
    return p


def save(path,**obj):
    with path.open("x",encoding="utf8") as f:
        json.dump(dict(designation=MARK,**obj),f,ensure_ascii=False,allow_nan=False,indent=2)
