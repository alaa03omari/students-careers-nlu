"""Check entity exposure and near duplicates independently of model scoring."""
from collections import Counter,defaultdict
import json
import sys
import re

from .dataset import HERE,MARK,build,canonical,templates,require,read,digest,ARTIFACT


def grams(s):
    return {s[i:i+3] for i in range(max(1,len(s)-2))}


def nearest(train,hold):
    inv = defaultdict(list)
    sizes = []
    for index,s in enumerate(train):
        features = grams(s)
        sizes.append(len(features))
        for g in features:
            inv[g].append(index)
    best = []
    for s in hold:
        features = grams(s)
        shared = Counter(j for g in features for j in inv[g])
        best.append(max((n/(sizes[j]+len(features)-n) for j,n in shared.items()),default=0))
    return dict(max_jaccard=max(best),at_least_70pct=sum(x>=.7 for x in best),n=len(best))


def profile(rows,hold):
    values = {(s["name"],canonical(s["value"])) for r in rows for s in r["slots"]}
    target = [(s["name"],canonical(s["value"])) for r in hold for s in r["slots"]]
    forms = lambda bank: sorted({t for r in bank for t in templates(r)})
    return dict(exposed=sum(s in values for s in target),mentions=len(target),unique=len(set(target)),
                unique_exposed=len(set(target)&values),
                messages=nearest([canonical(r["text"]) for r in rows],[canonical(r["text"]) for r in hold]),
                masked_segments=nearest(forms(rows),forms(hold)))


def main(name):
    require(re.fullmatch(r"experimental_weakly_supervised_not_approved_\d{8}T\d{6}Z",name),"Bad run name")
    run = HERE/"runs"/name
    data,stats = build(read(run/"manifest.json")["stats"]["diagnostic"])
    require(read(run/"manifest.json")["stats"]==stats,"Snapshot changed")
    for key,rows in (("train_additions",data["train"][-stats["added"]["messages"]:]),("challenge",data["challenge"])):
        require([json.loads(s) for s in (run/(key+".jsonl")).read_text("utf8").splitlines()]==rows,"Export mismatch")
    arm = read(run/"agreement.json")["arms"]["phase3"]
    require(digest(run/ARTIFACT)==arm["checkpoint_sha256"],"Weights changed")
    original = data["train"][:-stats["added"]["messages"]]
    metrics = {k:profile(data["train"],data[k]) for k in ("validation","challenge")}
    metrics["original_validation"] = profile(original,data["validation"])
    for key,rows in (("before",original),("after",data["train"])):
        metrics[key] = len({form for r in rows if r["orthography"]=="arabizi"
                            for s,form in zip(r["segments"],templates(r)) if s["intent"]!="no_task"})
    summary = dict(designation=MARK,**metrics)
    with (run/"overlap.json").open("x",encoding="utf8") as f:
        json.dump(summary,f,indent=2)
    print(summary)


if __name__=="__main__":
    main(sys.argv[1])
