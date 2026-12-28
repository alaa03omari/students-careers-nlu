"""Regenerate the paired appendix, with no model or data updates."""
import sys
from .common import directory,read,require,digest,MARK,verify


def pct(x):
    return "—" if x is None else f"{100*x:.2f}%"


def frac(n,d):
    return f"{n}/{d} ({pct(n/d)})" if d else "—"


def main(run):
    validation = read(run/"validation.json")
    challenge = read(run/"challenge.json")
    require(validation["lock"]==challenge["lock"],"Lock changed")
    require(read(run/"decision.json")["validation_sha256"]==digest(run/"validation.json"),"Invalid selection")
    arms = validation["arms"]
    lines = ["# Phase 4 | Paired measurements", "", "**"+MARK+"**", "",
             "All numbers describe weak-label agreement. P1 is the earlier MARBERT, P2 the matched AraBERT, P3 the controlled Phase 3 model. A–D are Phase 4. D adds a separate dialect encoder to C. No human accuracy estimate.", "",
             "Intent and act use supplied boundaries except where marked joint. Full requires all predicted segment boundaries, intents and owned typed spans to match. Extended also requires acts and any eligible dialect. FP share uses predicted entities. FP messages counts messages with at least one false entity. Empty gives messages with any false entity among slot-free references. Dashes indicate missing support."]

    def table(title,columns,rows):
        lines.extend(["","### "+title,"","| "+" | ".join(columns)+" |","|"+"|".join(["---"]+["---:"]*(len(columns)-1))+"|"])
        for cells in rows:
            require(len(cells)==len(columns),"Wrong table width")
            lines.append("| "+" | ".join(map(str,cells))+" |")

    for split,source in (("Validation",validation),("Challenge",challenge)):
        lines.extend(["","## "+split])
        states = source["arms"]
        intents,decoders,errors,sections = [],[],[],[]
        for k,v in states.items():
            s = v["slices"]
            a = s["all"]
            m = v["metrics"]
            z = s["style/arabizi"]
            intents.append([k,pct(m["intent"]["macro_supported"]["f1"]),pct(a["intent"]),pct(a["task"]),
                            pct(z["intent"]),pct(z["task"]),pct(m["intent_joint"]["micro"]["f1"]),
                            pct(a["act"]),pct(a["dialect"]),a["counts"]["raw_invalid"]])
            for name,d in a["decoders"].items():
                if name=="gated" and k not in ("C","D"):
                    continue
                c = d["counts"]
                multi = s["multi_intent"]["decoders"][name]["counts"]
                decoders.append([k+" "+name,c["slot_tp"],c["slot_pred"],pct(d["slot"]["precision"]),
                                 pct(d["slot"]["recall"]),pct(d["slot"]["f1"]),pct(d["owned"]["f1"]),
                                 pct(d["fp_share"]),frac(multi["full"],multi["messages"]),frac(c["full"],c["messages"])])
            d = a["decoders"]["segment"]
            c = d["counts"]
            errors.append([k,c["false_positive"],pct(d["fp_message_rate"]),frac(c["spurious_on_empty"],c["no_slot_messages"]),
                          c.get("wrong_type",0),c.get("overlap_error",0),c.get("disjoint",0),c["wrong_owner"],
                          frac(c["novel_found"],c["novel_ref"]),frac(c["all_tasks"],c["messages"])])
        table("Intent, act and dialect",["Model","Intent macro-F1","Micro-F1","Task","Arabizi","Arabizi task","Joint F1","Act","Dialect","Invalid I"],intents)
        table("Decoders, pooled exact counts",["Model / mode","TP","Pred","Precision","Recall","Slot F1","Owner F1","FP share","Multi-intent full","Full"],decoders)
        table("Segment decoder errors",["Model","FP","FP messages","Empty","Type only","Overlap","Disjoint","Wrong links on exact spans","Unseen recall","Extended"],errors)
        for key in states["P1"]["slices"]:
            for k,v in states.items():
                a = v["slices"][key]
                c = a["counts"]
                d = a["decoders"]["segment"]
                sections.append([key,k,c["messages"],c["intent_n"],pct(a["intent"]),pct(a["task"]),pct(a["dialect"]),
                                 pct(a["act"]),pct(d["slot"]["f1"]),pct(d["owned"]["f1"]),
                                 c["segments_exact"],c["intent_joint_exact"],d["counts"]["links_exact"],d["counts"]["full"]])
        for task in ("intent","act","dialect"):
            data = []
            for label in states["P1"]["metrics"][task]["labels"]:
                cs = [v["metrics"][task]["per_class"][label] for v in states.values()]
                if cs[0]["support"]:
                    data.append([label,cs[0]["support"]]+[pct(r["f1"]) for r in cs])
            if data:
                table(task.title()+" per-class F1",["Label","N",*states],data)
        for mode in ("constrained","segment"):
            table("Exact slot F1 by type, "+mode,["Type","N",*states],
                  [[n,t["support"]]+[pct(v["slot_types"][mode][n]["f1"]) if t["support"] else "—" for v in states.values()]
                   for n,t in states["P1"]["slot_types"][mode].items()])
        table("Slices with segment decoder",["Group","Model","Msgs","Segs","Intent","Task","Dialect","Act","Slot F1","Owner F1","Seg exact","Intent exact","Links exact","Full"],sections)
    lines.extend(["","## Runtime and provenance"])
    table("Synchronized forward passes on validation",["Model","n","Median ms","P95 ms","Mean ms","Peak MiB","Reserved MiB"],
          [[k,v["runtime"]["observations"]]+[f'{v["runtime"][f]:.2f}' for f in
            ("single_median_ms","single_p95_ms","single_mean_ms","peak_allocated_mib","peak_reserved_mib")] for k,v in arms.items()])
    table("Checkpoint SHA-256",["Arm","Fingerprint"],list(validation["lock"]["weights"].items()))
    lines.extend(["","D requires both the C and D weights. See validation.json and challenge.json for full confusion matrices with reference rows and prediction columns."])
    verify()
    with (run/"TABLES.md").open("x",encoding="utf8") as stream:
        stream.write("\n".join(lines)+"\n")


if __name__=="__main__":
    main(directory(sys.argv[1]))
