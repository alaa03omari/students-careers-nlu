"""Agreement with weak proposals only. Rows are references, columns are predictions."""
from statistics import mean


def ratio(n, d):
    return n / d if d else 0.0


def score(tp, predicted, reference):
    return dict(tp=tp, predicted=predicted, support=reference, precision=ratio(tp, predicted),
                recall=ratio(tp, reference), f1=ratio(2*tp, predicted+reference))


def summarize(classes):
    populated = [m for m in classes.values() if m["support"]]
    micro = score(*(sum(m[k] for m in classes.values()) for k in ("tp", "predicted", "support")))
    macro = {k: mean(m[k] for m in populated) if populated else None for k in ("precision", "recall", "f1")}
    return dict(micro=micro, macro_supported=macro, per_class=classes)


def classify(pairs, names):
    matrix = [[0]*len(names) for _ in names]
    for ref,pred in pairs:
        matrix[ref][pred] += 1
    result = summarize({name:score(matrix[i][i], sum(row[i] for row in matrix), sum(matrix[i]))
                        for i,name in enumerate(names)})
    result.update(accuracy=result["micro"]["recall"] if pairs else None, labels=names,
                  confusion_reference_rows=matrix)
    return result


def spans(pairs, names):
    classes = {}
    for name in names:
        counts = [0,0,0]
        for ref,pred in pairs:
            for i,values in enumerate((ref & pred,pred,ref)):
                counts[i] += sum(key[0] == name for key in values)
        classes[name] = score(*counts)
    result = summarize(classes)
    result.update(exact_messages=sum(a == b for a,b in pairs), messages=len(pairs))
    return result


def aggregate(items, labels):
    result = {}
    for key in ("intent","act","dialect","bio","boundary"):
        result[key] = classify([p for item in items for p in item[key]], labels[key])
    for key in ("intent","act"):
        result[key+"_joint"] = spans([r[key+"_joint"] for r in items], labels[key])
    result["segments"] = spans([r["segments"] for r in items], ["segment"])
    result["slots"] = spans([r["slots"] for r in items], [s[2:] for s in labels["bio"] if s.startswith("B-")])
    return result
