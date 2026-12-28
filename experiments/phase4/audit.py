"""Rebuild per-epoch training hashes and measure overlap after evaluation; never modify inputs."""
import sys
import json
from collections import Counter
from .common import (P3,HERE,MARK,read,partition,directory,save,require,sha,canonical,templates,verify)
from .augment import dialect_rows
from experiments.phase3.overlap import nearest


def audit(run):
    from .context import modified
    verify()
    train = partition("train")
    validation = partition("validation")
    require((run/"challenge.json").exists(),"Only after final evaluation")
    hold = [json.loads(s) for s in (P3/"challenge.jsonl").read_text("utf8").splitlines()]
    extra = dialect_rows(train)
    forms = lambda rows: {t for r in rows for t in templates(r)}
    messages = lambda rows: {canonical(r["text"]) for r in rows}
    values = lambda rows: {(s["name"],canonical(s["value"])) for r in rows for s in r["slots"]}
    keys = messages(train)|{canonical(t) for t in extra}
    patterns = forms(train)|{canonical(t) for t in extra}
    surface = values(train)
    expanded = set(surface)
    counts = Counter()
    for epoch in range(1,6):
        rows = list(modified(train,epoch))
        logged = read(run/"C"/f"epoch-{epoch}-views.json")
        require(sha("|".join(r["id"] for r in rows).encode())==logged["id_sequence_sha256"],"Regeneration mismatch")
        counts.update(logged["changed_mentions"])
        keys |= messages(rows)
        require(forms(rows)<=patterns,"Unexpected form")
        expanded |= values(rows)
    result = {}
    for split,rows in (("validation",validation),("challenge",hold)):
        targets = [(s["name"],canonical(s["value"])) for r in rows for s in r["slots"]]
        require(not (messages(rows)&keys or forms(rows)&patterns),"Exact overlap")
        result[split] = dict(messages=len(rows),mentions=len(targets),unique_pairs=len(set(targets)),
                original_seen=sum(t in surface for t in targets),expanded_seen=sum(t in expanded for t in targets),
                new_overlap=sorted((expanded-surface)&values(rows)),exact_messages=0,exact_forms=0,
                raw=nearest(sorted(keys),sorted(messages(rows))),masked=nearest(sorted(patterns),sorted(forms(rows))),
                dialect_only=nearest([canonical(t) for t in extra],sorted(forms(rows))))
    result["training"] = dict(source=len(train),additional_dialect=len(extra),unique_surface_pairs=len(surface),
                           expanded_pairs=len(expanded),changes_across_epochs=counts,unique_messages=len(keys))
    print(MARK,result,flush=True)
    save(run/"overlap.json",**result)


if __name__=="__main__":
    audit(directory(sys.argv[1]))
