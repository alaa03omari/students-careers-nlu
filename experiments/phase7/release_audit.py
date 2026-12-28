"""Read-only historical checks and Phase 7 delivery evidence. No model or data release."""
from .workflow import *
from experiments.phase6.seal import seal as verify_previous


def delivery():
    check(digest(P6/"fingerprints.json")==INDEX,"Incorrect parent")
    verify_previous()
    status={}
    for pool in POOLS:
        with connection(pool) as db:
            check(not db.execute("SELECT 1 FROM locks").fetchone(),"Unexpected live seal")
            status[pool]=summary(db)
            ids={i for i, in db.execute("SELECT id FROM local.records")}
            check(ids==set(read(HERE/"pools"/(pool+".json"))["pending_ids"]),"Queue drift")
            for ident in ids:
                r,events=history(db,ident)
                check(len(events)==2 and state(events)=="pending_review" and r["provenance"]["origin"]=="pilot"
                      and r["pool"]=="development","Unexpected submission")
    test=(HERE/"tests.log").read_text("utf8")
    check(test.strip().endswith("OK") and "Ran 141 tests" in test,"Test count drift")
    queue=read(HERE/"candidate_queue.json")["records"]
    check(len(queue)==len(set(x["id"] for x in queue))==20,"Unexpected candidates")
    tags=Counter(t for r in queue for t in r["triage_only"])
    pointers=read(HERE/"diagnostic_queue.json")["records"]
    check(not {x["id"] for x in queue}&{x["id"] for x in pointers},"Queue collision")
    taxonomy=read(HERE/"taxonomy.json")
    check({k:taxonomy[k] for k in vocabulary()}==vocabulary(),"Taxonomy drift")
    zero={k:{n:0 for n in taxonomy[k]} for k in ("intent","slot","dialect","orthography")}
    snapshot=dict(snapshot_utc=now(),phase6_sha256=INDEX,
          historical_checks="Phase 6 seal and inherited locks",references=digest(HERE/"references.json"),
          workflow="independent double review, separate adjudication and explicit approval",
          readiness="blocked",approval_automation=False,emotion_calibration="blocked",production_eligible=False,
          collected_independent=0,approved_eval_target=300,approved_coverage=zero,pools=status,
          pilot_priority_signals=tags,generated_pending=len(queue),historical_diagnostic_pointers=len(pointers),
          evaluation_frozen=False,evaluation_performed=False,human_metrics=None,
          queue_input=digest(HERE/"pilot.tsv"),test_count=141,protected_partition_access=False,
          schema_sha={f:digest(ROOT/"src/data"/f) for f in ("v2_schemas.py","taxonomy.py","v2_normalization.py")},
          mutable_exclusions=["work","__pycache__"],python=sys.version)
    manifest=HERE/"manifest.json"
    if manifest.exists():
        previous=read(manifest)
        snapshot["snapshot_utc"]=previous["snapshot_utc"]
        check(previous==dict(designation=MARK,**snapshot),"Manifest drift")
    else:
        write(manifest,**snapshot)
    frozen={}
    for p in sorted(HERE.rglob("*")):
        name=p.relative_to(HERE)
        if p.is_file() and name.parts[0] not in ("work","__pycache__") and p.name!="fingerprints.json":
            frozen[name.as_posix()]=digest(p)
            if p.suffix==".md":
                for link in re.findall(r"\]\((.*?)\)",p.read_text("utf8")):
                    check(link=="fingerprints.json" or (p.parent/link).exists(),"Missing report link "+link)
    write(HERE/"fingerprints.json",files=frozen)
    print(MARK,len(frozen),"files sealed",digest(HERE/"fingerprints.json"))


def verify():
    for n,h in read(HERE/"fingerprints.json")["files"].items():
        path=(HERE/n).resolve()
        check(path.is_relative_to(HERE) and digest(path)==h,n)
        if path.suffix==".md":
            for link in re.findall(r"\]\((.*?)\)",path.read_text("utf8")):
                check((path.parent/link).exists(),"Missing report link "+link)
    check(digest(P6/"fingerprints.json")==INDEX,"Incorrect parent")
    print("Phase 7 delivery hashes verified")


if __name__=="__main__":
    verify() if (HERE/"fingerprints.json").exists() else delivery()
