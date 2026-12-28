"""Per-message failures on original offsets. Weak-label agreement only."""
from collections import Counter
from experiments.phase3.evaluate import groups
from .data import require, MARK


def classify_errors(row,item,offsets,names):
    ref = {s[:3]:s[3] for s in item["owners"]}
    guess = {s[:3]:s[3] for s in item["decoded"]["segment"]}
    missed,extra = sorted(ref.keys()-guess.keys()),sorted(guess.keys()-ref.keys())
    wrong = [dict(slot=s,reference=ref[s],predicted=guess[s]) for s in sorted(ref.keys()&guess.keys())
             if ref[s]!=guess[s]]
    intent_errors = [dict(segment=s["segment_id"],ref=names[i],pred=names[j])
                     for s,(i,j) in zip(row["segments"],item["intent"],strict=True) if i!=j]
    def char_ranges(values):
        return sorted((offsets[a][0],offsets[b-1][1]) for _,a,b in values)
    expected,actual = map(char_ranges,item["segments"])
    flags = []
    if expected!=actual:
        flags.append("boundary")
    if intent_errors:
        flags.append("intent")
    if missed:
        flags.append("missing")
    if extra:
        flags.append("extra")
    if wrong:
        flags.append("owner")
    patterns = []
    for n,a,b in extra:
        if any(x==a and y==b for _,x,y in missed):
            patterns.append("wrong_type")
        elif any(a<y and b>x for _,x,y in missed):
            patterns.append("overlap")
        else:
            patterns.append("disjoint")
    full = item["intent_joint"][0]==item["intent_joint"][1] and ref==guess
    require(full==(not flags),"Failure decomposition inconsistent")
    return dict(designation=MARK,id=row["id"],slices=list(groups(row)),full=full,errors=flags,
                reference_segments=expected,predicted_segments=actual,intent_errors=intent_errors,
                missing=missed,extra=extra,extra_kind=patterns,wrong_owner=wrong,
                oracle_owner_errors=len(item["owners"]-item["oracle"]),
                counts=dict(intent_correct=len(item["intent"])-len(intent_errors),intent=len(item["intent"]),
                            exact=len(ref.keys()&guess.keys()),reference=len(ref),predicted=len(guess),
                            linked=len(ref.keys()&guess.keys())-len(wrong)))


def summary(records):
    results = {}
    for group in ("all","multi_segment","multi_intent","long","style/arabizi"):
        rows = [r for r in records if group in r["slices"]]
        combos,overlap,stages,exclusive = Counter(),Counter(),Counter(),Counter()
        for r in rows:
            flags = set(r["errors"])
            overlap.update(sorted(flags))
            combos["+".join(r["errors"]) or "pass"] += 1
            seg = "boundary" in flags
            intention = "intent" in flags
            entity = bool(flags & {"missing","extra"})
            ownership = "owner" in flags
            stage = ("boundary" if seg else "intent" if intention else "entities" if entity
                     else "ownership" if ownership else "pass")
            stages[stage] += 1
            if not seg and not intention:
                exclusive["joint_intent_exact"] += 1
            if not (entity or ownership):
                exclusive["links_exact"] += 1
            if not flags:
                exclusive["pass"] += 1
            elif flags=={"boundary"}:
                exclusive["boundary_only"] += 1
            elif flags=={"intent"}:
                exclusive["intent_only"] += 1
            elif flags=={"owner"}:
                exclusive["owner_only"] += 1
            elif flags <= {"missing","extra"}:
                exclusive["entities_only"] += 1
            else:
                exclusive["multiple_components"] += 1
        require(sum(stages.values())==len(rows)==sum(combos.values()),"Invalid counts")
        results[group] = dict(messages=len(rows),overlapping=overlap,exact_combinations=combos,
                              first_failure=stages,attribution=exclusive)
    return results
