"""Score original offsets only. No test loader. Missing task outputs remain unscored."""
from collections import Counter
from src.data.careers.review import approved_development


def exact(gold, predicted):
    tp=sum((gold & predicted).values())
    ng,np=gold.total(),predicted.total()
    return dict(tp=tp, fp=np-tp, fn=ng-tp, precision=tp/np if np else None,
                recall=tp/ng if ng else None, f1=2*tp/(ng+np) if ng+np else None)


def task_scores(gold, predictions):
    if not gold or set(predictions)!={r.id for r in gold} or len(predictions)!=len(gold):
        raise ValueError("One prediction per record is required")
    scores={}
    hits=Counter()
    for task in ("segments","intent","multi_intent","dialogue_act","slots","emotion"):
        refs,preds=Counter(),Counter()
        for r in gold:
            pred=predictions[r.id]
            def tokens(data):
                if task=="emotion":
                    return [x["label"] if isinstance(x,dict) else x for x in data["emotion"]]
                if task=="slots":
                    return [(s["name"],s["start"],s["end"],s["value"]) for s in data["slots"]]
                if task=="multi_intent":
                    return [s["intent"] for s in data["segments"]]
                return [(s["start"],s["end"],s.get(task)) for s in data["segments"]]
            if (task=="emotion" and not pred.get("emotion")) or (
                    task=="dialogue_act" and any(not s.get("dialogue_act") for s in pred["segments"])):
                scores[task]=None
                break
            truth=tokens(r.model_dump(mode="json"))
            guess=tokens(pred)
            refs.update((r.id,t) for t in truth)
            preds.update((r.id,t) for t in guess)
            hits[task]+=int(Counter(truth)==Counter(guess))
        else:
            scores[task]=dict(**exact(refs,preds),message_exact=hits[task]/len(gold))
    for key in ("dialect","language","script_style"):
        scores[key]=None if any(not p.get(key) for p in predictions.values()) else {
            "accuracy":sum(getattr(r,key).value==predictions[r.id][key] for r in gold)/len(gold)}
    return scores


def score_validation(predictions):
    records=approved_development("validation")
    return dict(split="validation",source="human-approved",messages=len(records),
                tasks=task_scores(records,predictions))
