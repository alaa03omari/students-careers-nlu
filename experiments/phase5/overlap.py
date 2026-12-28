"""Independent replay of the fixed input checks. Never reads challenge examples."""
import sys
from collections import Counter
from experiments.phase3.overlap import nearest
from .data import (MARK,project,partition,dialect_rows,views,canonical,templates,read,save,
                   signatures,verify,directory,require,describe,SLOTS)


def structure(r):
    return (r["dialect"],r["language"],r["orthography"],
            [(s["segment_id"],s["intent"],s["dialogue_act"]) for s in r["segments"]],
            [(s["slot_id"],s["name"],s["segment_id"]) for s in sorted(r["slots"],key=lambda s:s["start"])])


def check_structure(src,dst):
    require(structure(src)==structure(dst),"Structural changes")
    text = dst["text"]
    previous = 0
    for s in dst["segments"]:
        require(previous<=s["start"]<s["end"]<=len(text),"Segment order")
        previous = s["end"]
    for slot in dst["slots"]:
        a,b = slot["start"],slot["end"]
        require(text[a:b]==slot["value"],"Mismatched surface")
        owners = [s["segment_id"] for s in dst["segments"] if s["start"]<=a<b<=s["end"]]
        require(len(owners)==1 and slot["segment_id"] in (None,*owners),"Ownership changed")


def values(rows):
    return {(s["name"],canonical(s["value"])) for r in rows for s in r["slots"]}


def main(run):
    original = partition("train")
    base = project()
    val = partition("validation")
    design = read(run/"design.json")
    require(design["train"]==describe(base) and design["validation"]==describe(val),"Changed data")
    originals = values(original)
    all_train = set()
    expressions = set()
    all_forms = set()
    changes = Counter()
    aux = [canonical(t) for t in dialect_rows(base)]
    for epoch in range(6):
        rows = base if not epoch else list(views(base,epoch))
        require(signatures(rows)==design["checks"][str(epoch)]["sha256"],"Replay failure")
        for s,r,b in zip(original,rows,base,strict=True):
            check_structure(s,r)
            if epoch:
                changes.update(x["name"] for x,y in zip(r["slots"],b["slots"],strict=True) if x["value"]!=y["value"])
        all_train |= values(rows)
        expressions.update(canonical(r["text"]) for r in rows)
        all_forms.update(t for r in rows for t in templates(r))
    hold = values(val)
    expressions.update(aux)
    all_forms.update(aux)
    targets = [canonical(r["text"]) for r in val]
    hold_forms = {t for r in val for t in templates(r)}
    require(not all_forms & hold_forms and not set(targets)&expressions,"Template or message leakage")
    require(not {v for _,v in all_train}&{v for _,v in hold},"Surface overlap")
    mentions = [(s["name"],canonical(s["value"])) for r in val for s in r["slots"]]
    base_values = values(base)
    slots = {}
    for name in SLOTS:
        terms = [x for x in mentions if x[0]==name]
        slots[name] = dict(validation=len(terms),unique=len(set(terms)),old_seen=sum(t in originals for t in terms),
                           common_seen=sum(t in base_values for t in terms),
                           expanded_seen=sum(t in all_train for t in terms),changed=changes[name])
    result = dict(original_seen=sum(t in originals for t in mentions),held_mentions=len(mentions),held_unique=len(hold),
                  common_unique=len(values(base)),expanded_unique=len(all_train),held_seen=0,
                  exact_forms=0,exact_messages=0,auxiliary_unique=len(set(aux)),per_type=slots,
                  nearest_messages=nearest(sorted(expressions),targets),
                  nearest_masked=nearest(sorted(all_forms),sorted(hold_forms)),
                  regenerated_epochs=5,total_changed=sum(changes.values()),structure_preserved=True)
    save(run/"overlap.json",**result)
    print(MARK,result)


if __name__=="__main__":
    main(directory(sys.argv[1]))
