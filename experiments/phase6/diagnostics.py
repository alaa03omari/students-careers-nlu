"""Freeze the multi-intent failure diagnosis before trying any new decoder."""
from .tables import *
from datetime import datetime,timezone
from itertools import chain


def witness(event,row,p,case,context):
    ref={(s["name"],s["start"],s["end"]) for s in row["slots"]}
    slots={s[:3] for s in unpack(p["bio"]["segment"])}
    extra=sorted(slots-ref)
    true=sorted(ref-slots)
    def span(t):
        n,a,b=t
        return f"{n} [{a},{b})"
    if event in ("boundary","missing_intent","incorrect_intent","displaced_intent","swap","duplicate_intent","intent_only"):
        seq=lambda items:" + ".join(f"{label}[{a},{b})" for a,b,label in items)
        return seq([(s["start"],s["end"],s["intent"]) for s in row["segments"]])+" → "+seq(p["pred"])
    if event=="missing_entity":
        return "No overlapping prediction for "+next(span(t) for t in true if not any(t[1]<y and t[2]>x for _,x,y in slots))
    if event=="hallucination":
        return "Extra "+next(span(t) for t in extra if not any(t[1]<y and t[2]>x for _,x,y in ref))
    if event in ("wrong_type","span"):
        for t in extra:
            if event=="span" and any(t[1:]==s[1:] for s in ref):
                continue
            for s in sorted(ref):
                if (event=="wrong_type" and t[1:]==s[1:]) or (event=="span" and t[1]<s[2] and t[2]>s[1]):
                    return span(s)+" → "+span(t)
    if event in ("context_loss","long_context_loss"):
        for x in context:
            if x["id"]!=row["id"]:
                continue
            j=x["index"]
            s=row["segments"][j]
            expected={t for t in ref if s["start"]<=t[1]<t[2]<=s["end"]}
            if x["isolated_intent"]==s["intent"] and set(map(tuple,x["isolated_spans"]))==expected:
                diff=len(set(map(tuple,x["full_spans"]))^expected)
                if diff or p["given"][j]!=s["intent"]:
                    return f"Segment {j+1} correct alone. Full window {s['intent']} → {p['given'][j]}, {diff} span-set differences"
    if event in ("false_null","wrong_owner","cross_segment","unresolved"):
        return str(sorted(unpack(p["bio"]["segment"])-owner_keys(row),key=str)[:2])
    return f"{len(row['text'])} characters, {case['counts']['intent_hits']}/{len(row['segments'])} intents, {len(true)} missed, {len(extra)} extra"


CAUSE={
    "missing_intent":"A reference task is absent from the predicted multiset. Classification or segmentation.",
    "incorrect_intent":"Non-no_task wrong class on a reference segment. Classification or weak-label ambiguity.",
    "duplicate_intent":"An overproduced task occurs at least twice. Repeated classification or oversegmentation.",
    "boundary":"At least one segment endpoint differs. Boundary head or tokenization.",
    "displaced_intent":"A missing task occurs on a different correct range. Possible contextual confusion, not proof of a swap.",
    "swap":"Correct boundaries and task multiset with incorrect assignment. Segment-intent association.",
    "missing_entity":"No prediction overlaps a reference. BIO evidence or decoder suppression.",
    "wrong_type":"Matching endpoints with different type. Type discrimination or weak-label ambiguity.",
    "span":"Noncoincident overlapping prediction. BIO, offsets or decoding. May also differ in type.",
    "hallucination":"Predicted entity disjoint from every reference. False detection or incomplete weak labels.",
    "wrong_owner":"An exact typed span has a different owner. Attachment or predicted segmentation.",
    "nullable_reference":"Explicitly nullable annotation. No inferred ambiguity from text alone.",
    "false_null":"An attached reference has a null prediction on its exact span. Link head.",
    "cross_segment":"A predicted owner tuple does not contain its span. Containment prevents remote assignment.",
    "unresolved":"No unique predicted container. Distinct from null.",
    "truncated":"Truncated input. Encoder forbids truncation and fails above 512 tokens.",
    "long_failure":"Failed message with at least 120 characters. Length and density are confounded.",
    "context_loss":"At least one isolated segment matches intent and typed entities, then fails in full context under fixed boundaries. Window sensitivity.",
    "long_context_loss":"Context loss in a long message. Position and surrounding text both change.",
    "single_sentence":"No terminal punctuation between adjacent task starts. Coverage proxy, not a sentence parser."
}


def run():
    data,sources=read_all({})
    rows=partition("validation")
    lookup={r["id"]:(idx,r) for idx,r in enumerate(rows)}
    proof={}
    recurring={}
    for arm,seeds in data.items():
        passes=Counter()
        for seed,d in seeds.items():
            score=sources[seed,arm]
            for c in d["cases"]:
                i,row=lookup[c["id"]]
                passes[c["id"]]+=int("complete" in c["events"])
                for event in c["events"]:
                    if event in CAUSE and event not in proof:
                        example=witness(event,row,score["rows"][i],c,score["context"])
                        proof[event]=f"{arm} {seed}, V{i+1:03} · "+example
        recurring[arm]=dict(sorted(Counter(passes.values()).items()))
    lines=["# Phase 6 · Multi-intent diagnosis","",MARK,"",
           "Weak-label disagreement or coverage flags, not human judgments. Each cell is the number of affected messages out of 113, averaged over five seeds with sample SD. Events overlap. Examples use anonymous one-based validation indices, labels and original half-open offsets. A dash indicates no observed example. Proposed causes are hypotheses.","",
           "| Event | A | B | C | Definition and interpretation | First observed example |","|---|---|---|---|---|---|"]
    for name,desc in CAUSE.items():
        values=[ms((r["taxonomy"][name] for r in data[k].values()),1) for k in ARMS]
        lines.append("| "+" | ".join([name,*values,desc,proof.get(name,"—")])+" |")
    lines.extend(["","## Exact matches across repeated runs","",
                  "The columns count multi-intent messages by the number of seeds that match them completely. The same messages recur in every run.","",
                  "| Arm | 0 | 1 | 2 | 3 | 4 | 5 |","|---|---|---|---|---|---|---|"])
    for a in ARMS:
        lines.append("| "+a+" | "+" | ".join(str(recurring[a].get(n,0)) for n in range(6))+" |")
    lines.extend(["","## Same validation messages under different windows","",
                  "Each of the 265 reference segments is evaluated alone and inside the full message. The same segment decoder is forced to the reference endpoints in both windows. An exact segment requires the correct intent and all typed entities. No validation labels enter the model input. These are diagnostic oracle boundaries. Changed positions, padding and tokenization can contribute. They do not measure causal attention effects.","",
                  "| Arm | Identical token sequences | Alone exact | Full exact | Helped | Hurt |","|---|---|---|---|---|---|"])
    for a in ARMS:
        lines.append("| "+a+" | "+" | ".join(ms((r["context"][n] for r in data[a].values()),1)
                  for n in ("same_tokens","joint_isolated","joint_full","joint_gain","joint_loss"))+" |")
    lines.extend(["","## Held-out entity values and word reuse","",
                  "A complete canonical value is always unseen. Separate references with no word in common with any same-type training entity from those with some shared words. Use the union of actual static and dynamic views to define identical subsets for all arms. These are typed recall rates on fixed references. A zero denominator is unscorable. See TABLES.md for false positives.","",
                  "| Slot | No word overlap N | A | B | C | Some overlap N | A | B | C |","|---|---|---|---|---|---|---|---|---|"])
    safe_bank()
    static=project()
    vocab=defaultdict(set)
    for i in range(6):
        expanded=list(views(static,i)) if i else static
        require(signatures(expanded)==read(HERE/"overlap.json")["replay"][str(i)]["sha256"],"Training drift")
        for r in expanded:
            for s in r["slots"]:
                vocab[s["name"]].update(canonical(s["value"]).split())
    buckets=defaultdict(list)
    for i,row in enumerate(rows):
        for s in row["slots"]:
            n=s["name"]
            t=(i,n,s["start"],s["end"])
            common=bool(vocab[n].intersection(canonical(s["value"]).split()))
            for label in (n,"all"):
                buckets[label,common].append(t)
    hits={k:{(i,n,a,b) for i,p in enumerate(v["rows"]) for n,a,b,o in p["bio"]["segment"]} for k,v in sources.items()}
    for name in [*SLOTS,"all"]:
        row=[name]
        for shared in [False,True]:
            terms=set(buckets[name,shared])
            row.append(str(len(terms)))
            for a in ARMS:
                row.append(ms(len(terms&hits[s,a])/len(terms) for s in SEEDS) if terms else "—")
        lines.append("| "+" | ".join(row)+" |")
    with (HERE/"ERRORS.md").open("x",encoding="utf8") as f:
        f.write("\n".join(lines)+"\n")
    save(HERE/"diagnosis.json",created=datetime.now(timezone.utc).isoformat(),examples=proof,recurring=recurring,
         errors=digest(HERE/"ERRORS.md"),sources={f"{k}-{s}":digest(cell(s,k)/"analysis.json") for k in ARMS for s in SEEDS},
         counts={k:{x:describe_values(d["taxonomy"][x] for d in data[k].values()) for x in FLAGS} for k in ARMS})


if __name__=="__main__":
    run()
