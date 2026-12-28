"""Paired message bootstrap. Descriptive resampling only, no hyperparameter selection."""
import json
import sys
from collections import defaultdict
import numpy as np
from .data import ARMS,MARK,save,directory,require


def contrasts(a,b,c,d):
    return {"augmentation_only":b-a,"augmentation_with_presence":d-c,
            "presence_only":c-a,"presence_with_augmentation":d-b,
            "augmentation_main":((b-a)+(d-c))/2,"presence_main":((c-a)+(d-b))/2,
            "interaction":d-c-b+a}


def metrics(records,weights):
    def col(key):
        return np.array([r["counts"][key] for r in records],dtype=float)
    def mask(group):
        return np.array([group in r["slices"] for r in records],dtype=float)
    def fraction(num,den):
        return (weights@num)/(weights@den)
    matched,refs,pred = col("exact"),col("reference"),col("predicted")
    exact = np.array([r["full"] for r in records],dtype=float)
    return dict(slot=fraction(2*matched,refs+pred),owner=fraction(2*col("linked"),refs+pred),
                fp_share=fraction(pred-matched,pred),intent=fraction(col("intent_correct"),col("intent")),
                arabizi=fraction(col("intent_correct")*mask("style/arabizi"),col("intent")*mask("style/arabizi")),
                multi=fraction(exact*mask("multi_intent"),mask("multi_intent")),full=fraction(exact,mask("all")))


def compute(arms):
    ids = [r["id"] for r in arms["A"]]
    require(len(ids)==len(set(ids))==302 and all([r["id"] for r in group]==ids for group in arms.values()),"Pairing mismatch")
    rng = np.random.default_rng(505)
    w = np.vstack((np.ones(len(ids)),rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=3000)))
    data = {k:metrics(arms[k],w) for k in ARMS}
    output = {}
    for key in data["A"]:
        deltas = contrasts(*(data[arm][key] for arm in ARMS))
        output[key] = {k:dict(points=float(100*v[0]),interval=np.quantile(100*v[1:],[.025,.975]).tolist())
                       for k,v in deltas.items()}
    for key in ("full","multi"):
        output[key]["paired_flips"] = {}
        for first,second in ("AB","AC","BD","CD","AD"):
            pairs = [(x["full"],y["full"]) for x,y in zip(arms[first],arms[second])
                     if key=="full" or "multi_intent" in x["slices"]]
            output[key]["paired_flips"][first+second] = dict(gains=pairs.count((False,True)),losses=pairs.count((True,False)))
    return output


if __name__=="__main__":
    folder = directory(sys.argv[1])
    arms = defaultdict(list)
    for line in (folder/"message_diagnostics.jsonl").read_text("utf8").splitlines():
        r = json.loads(line)
        arms[r["arm"]].append(r)
    save(folder/"effects.json",seed=505,resamples=3000,units="percentage points",metrics=compute(arms))
