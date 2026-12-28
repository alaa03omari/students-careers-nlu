"""Render the fixed Phase 5 validation comparison from aggregate results."""
import json
import sys
from .data import MARK, read, directory, require, ARMS


def pct(v):
    return "—" if v is None else f"{100*v:.2f}"


def make(run):
    res = read(run/"validation.json")
    arms = res["arms"]
    ef = read(run/"effects.json")["metrics"]
    audit = read(run/"overlap.json")
    lines = ["# Phase 5 validation tables", "", MARK, "",
             "All performance values measure weak-label agreement on development records. Percentages use 0–100. Dashes indicate unavailable estimates. The primary decoder is segment. A uses neither change, B uses augmentation, C uses presence supervision and D uses both.", ""]
    def table(title,header,rows):
        lines.extend(["## "+title,"","| "+header+" |","|"+"---|"*(header.count("|")+1)])
        lines.extend("| "+" | ".join(map(str,row))+" |" for row in rows)
        lines.append("")
    def group(k,name="all"):
        return arms[k]["slices"][name]
    def dec(k,name="all",mode="segment"):
        return group(k,name)["decoders"][mode]
    def main():
        for k,a in arms.items():
            m = a["metrics"]
            g,d = group(k),dec(k)
            yield [k,*map(pct,[g["intent"],m["intent"]["macro_supported"]["f1"],g["task"],
                m["intent_joint"]["micro"]["f1"],a["arabizi"]["accuracy"],group(k,"style/arabizi")["task"],
                g["act"],g["dialect"],d["slot"]["f1"],d["owned"]["f1"],d["fp_share"],
                dec(k,"multi_intent")["complete"],d["complete"],d["counts"]["all_tasks"]/302])]
    table("Four-way comparison","Arm | Intent µ | Macro | Task only | Intent + span µ | Arabizi | Arabizi tasks | Act | Dialect | Exact unseen F1 | Owned F1 | FP share | Multi EM | EM | Extended EM",main())
    lines.append("µ denotes micro-F1. Task only excludes no_task. EM requires all segment spans, intents, typed entities and links. Extended EM adds dialogue acts and scored dialect. All 462 reference mentions are unseen.\n")
    for task in ("intent","act"):
        def classes():
            for n,m in arms["A"]["metrics"][task]["per_class"].items():
                row = [n,m["support"]]
                for a in arms.values():
                    c = a["metrics"][task]["per_class"][n]
                    row.append(f"{c['tp']}/{c['predicted']} · {pct(c['f1'])}" if m["support"] else "—")
                yield row
        table(task.title()+" on reference segments","Label | Support | A TP/pred · F1 | B | C | D",classes())
    def dialects():
        for name in ("jordanian","syrian","palestinian","lebanese","egyptian","gulf","saudi","iraqi","msa","mixed","unknown","not_applicable"):
            s = "dialect/"+name
            n = arms["A"]["slices"].get(s,{}).get("counts",{}).get("messages",0)
            row = [name,n]
            for k,a in arms.items():
                c = a["metrics"]["dialect"]["per_class"].get(name)
                row.append(f"{c['tp']}/{c['predicted']} · {pct(c['recall'])} · {pct(c['f1'])}" if c and c["support"] else "—")
            yield row
    table("Dialect agreement","Dialect | Messages | A TP/pred · recall · F1 | B | C | D",dialects())
    lines.append("Unknown and not_applicable are masked. The dialect head has no Gulf or mixed class. Saudi is a separate output. Script mixing does not imply a dialect.\n")
    names = arms["A"]["metrics"]["dialect"]["labels"]
    table("Dialect confusion on eligible messages","Arm | Reference | "+" | ".join(names),
        ([k,n,*r] for k,a in arms.items() for n,r in zip(names,a["metrics"]["dialect"]["confusion_reference_rows"]) if sum(r)))
    def slices():
        for s in arms["A"]["slices"]:
            if s=="all":
                continue
            for k in ARMS:
                g,d = group(k,s),dec(k,s)
                c = g["counts"]
                yield [s,k,c["messages"],c["intent_n"],*map(pct,[g["intent"],g["task"],g["act"],
                       d["slot"]["f1"] if d["slot"]["support"] else None,d["owned"]["f1"] if d["owned"]["support"] else None,
                       d["fp_share"],d["complete"]])]
    table("Overlapping slices","Slice | Arm | N | Segments | Intent | Task | Act | Slot F1 | Owned F1 | FP share | EM",slices())
    def types():
        for n,info in audit["per_type"].items():
            row = [n,*[info[x] for x in ("validation","unique","old_seen","expanded_seen","changed")]]
            for k in ARMS:
                t = arms[k]["slot_types"]["segment"][n]
                require(t["support"]==t["unseen"]==info["validation"] and t["tp"]==t["unseen_tp"],"Seen entity")
                row.append(f"{t['tp']}/{t['predicted']} · {pct(t['f1'])}")
            yield row
    table("Entity exposure and exact unseen F1","Type | Mentions | Values | Old seen | Now seen | Replacements in 5 epochs | A TP/pred · F1 | B | C | D",types())
    def modes():
        for k,a in arms.items():
            for mode,d in group(k)["decoders"].items():
                c = d["counts"]
                yield [k,mode,c["slot_tp"],c["slot_pred"],*map(pct,[d["slot"]["precision"],d["slot"]["recall"],d["slot"]["f1"],
                        d["owned"]["f1"],d["fp_share"],d["fp_message_rate"]]),c["wrong_owner"],c["crossing"],c["full"]]
    table("Identical logits with different BIO decoders","Arm | Mode | TP | Pred | P | R | F1 | Owned F1 | FP share | Messages with FP % | Owner errors on hits | Unresolved | EM count",modes())
    def errors():
        for s in ("all","multi_intent","long"):
            for k in ARMS:
                c = dec(k,s)["counts"]
                g = group(k,s)["counts"]
                yield [s,k,g["raw_invalid"],c["slot_ref"]-c["slot_tp"],c["false_positive"],
                       *[c.get(x,0) for x in ("wrong_type","overlap_error","disjoint","null_pred","wrong_owner")],
                       f"{c['spurious_on_empty']}/{c['no_slot_messages']}",f"{g['oracle_tp']}/{g['oracle_ref']}"]
    table("Primary extraction errors","Group | Arm | Illegal raw I | Missed | Extra | Wrong type | Other overlap | Disjoint | Null pred | Wrong link on hit | FP on empty | Gold-input links",errors())
    def exact():
        for s in arms["A"]["failure"]:
            for k in ARMS:
                c = group(k,s)["counts"]
                d = dec(k,s)["counts"]
                yield [s,k,c["messages"],f"{c['segments_tp']}/{c['segments_pred']}/{c['segments_ref']}",c["segments_exact"],
                       c["excess"],c["deficit"],f"{c['intent_tp']}/{c['intent_n']}",c["intent_joint_exact"],
                       d["links_exact"],d["full"],d["all_tasks"]]
    table("Message chain in counts","Group | Arm | N | Seg TP/pred/ref | Seg EM | Extra segments | Missing segments | Intent hits | Seg + intent EM | Link set EM | EM | Extended EM",exact())
    def attr():
        for s in arms["A"]["failure"]:
            for k,a in arms.items():
                f = a["failure"][s]
                yield [s,k,*[f["overlapping"].get(x,0) for x in ("boundary","intent","missing","extra","owner")],
                      *[f["attribution"].get(x,0) for x in ("boundary_only","intent_only","entities_only","owner_only","multiple_components","pass")]]
    table("Failure attribution in messages","Group | Arm | Seg | Intent | Missing | Extra | Owner | Only seg | Only intent | Only entities | Only owner | Multiple | Pass",attr())
    lines.append("The first five error columns overlap. The final six columns partition each group. Intent errors use reference segments. Wrong owners are measured only for correct typed coordinates. Missing and extra together count as one extraction component.\n")
    def effects():
        for n in ef["slot"]:
            row = [n]
            for metric in ef.values():
                e = metric[n]
                row.append(f"{e['points']:+.2f} [{e['interval'][0]:+.2f}, {e['interval'][1]:+.2f}]")
            yield row
    table("Factor effects in percentage points with paired 95% bootstrap intervals","Contrast | "+" | ".join(ef),effects())
    lines.append("Augmentation compares B−A and D−C. Presence compares C−A and D−B. Each main effect averages the two contrasts. Interaction is D−C−B+A. Lower FP share is better. Resampling messages ignores related templates and training-seed variation.\n")
    table("Paired exact-match flips","Change | All gains | All losses | Multi gains | Multi losses",
          ([pair,*[ef[x]["paired_flips"][pair][n] for x in ("full","multi") for n in ("gains","losses")]] for pair in ef["full"]["paired_flips"]))
    def speed():
        for k,a in arms.items():
            t = a["runtime"]
            last = json.loads((run/k/"training.jsonl").read_text().splitlines()[-1])
            yield [k,*[f"{x:.2f}" for x in (last["elapsed_s"],last["peak_mib"],t["median_ms"],t["p95_ms"],
                                         t["median_with_decoding_ms"],t["peak_allocated_mib"],t["peak_reserved_mib"])]]
    table("Local CUDA measurements","Arm | Train s | Train MiB | Median ms | p95 ms | Median incl. decode ms | Eval allocated MiB | Eval reserved MiB",speed())
    table("Checkpoint SHA-256","Arm | SHA-256",res["weights"].items())
    with (run/"TABLES.md").open("x",encoding="utf8") as f:
        f.write("\n".join(lines))


if __name__=="__main__":
    make(directory(sys.argv[1]))
