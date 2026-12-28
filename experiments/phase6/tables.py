"""Generate the development tables from paired, per-message evidence."""
from statistics import mean,stdev,median
from .analysis import *

BASE_NAMES = list(ARMS)


def flat(report,res):
    g=report["groups"]
    a,m=g["all"],g["multi"]
    c=m["counts"]
    return dict(intent=a["intent"]["micro"]["f1"],macro=a["intent"]["macro_supported"]["f1"],
                arabizi=g["style/arabizi"]["intent"]["accuracy"],jordanian=g["dialect/jordanian"]["dialect"],
                act=res["score"]["slices"]["all"]["act"],slot=a["scores"]["slot"]["f1"],slot_macro=a["slot_macro"],
                span=a["scores"]["span"]["f1"],fp=a["fp"],owned=a["scores"]["owned"]["f1"],
                single=g["single"]["exact"],multi=m["exact"],overall=a["exact"],
                boundary=m["scores"]["boundary"]["f1"],start=m["scores"]["start"]["f1"],
                segment_intent=m["scores"]["joint"]["f1"],given=m["intent"]["micro"]["f1"],
                count=c["count_exact"]/c["messages"],multi_slot=m["scores"]["slot"]["f1"],
                multi_owned=m["scores"]["owned"]["f1"],multi_fp=m["fp"],multi_span=m["scores"]["span"]["f1"],
                multi_ara=g["multi/arabizi"]["exact"],long=g["length/long"]["exact"])


def describe_values(xs):
    xs=list(xs)
    if any(x is None for x in xs):
        return None
    return dict(mean=mean(xs),sd=stdev(xs),min=min(xs),max=max(xs),
                min_seeds=[n for n,v in zip(SEEDS,xs) if v==min(xs)],
                max_seeds=[n for n,v in zip(SEEDS,xs) if v==max(xs)],values=xs)


def summarize(rows):
    return {key:describe_values(r[key] for r in rows) for key in rows[0]}


def decision(rows,reference):
    diffs=[{k:r[k]-b[k] for k in b} for r,b in zip(rows,reference,strict=True)]
    d=summarize(diffs)
    wins=sum(x["multi"]>0 for x in diffs)
    losses=sum(x["multi"]<0 for x in diffs)
    passed=dict(gain=d["multi"]["mean"]>=.02,consistent=wins>=4,single=d["single"]["mean"]>=-.01000001,
                overall=d["overall"]["mean"]>=-.01000001,fp=d["fp"]["mean"]<=0,
                slot=d["slot"]["mean"]>0,owned=d["owned"]["mean"]>0,
                jordanian=d["jordanian"]["mean"]>=-1/17-1e-8,arabizi=d["arabizi"]["mean"]>=-.02000001)
    return dict(summary=d,wins=wins,losses=losses,checks=passed,screen=all(passed.values()))


def pct(x):
    return "—" if x is None else f"{x*100:.2f}"


def ms(xs,factor=100):
    a=describe_values(xs)
    if a is None:
        return "—"
    return f"{a['mean']*factor:.2f} ± {a['sd']*factor:.2f}"


def read_all(variants):
    data={}
    sources={}
    for arm in BASE_NAMES+list(variants):
        parent=variants.get(arm,arm)
        data[arm]={}
        for seed in SEEDS:
            path=cell(seed,parent)
            source=path/"result.json"
            report=read(path/("analysis.json" if arm==parent else arm+".json"))
            require(report["source"]==digest(source),"Score source changed")
            if (seed,parent) not in sources:
                sources[seed,parent]=read(source)
            res=sources[seed,parent]
            report["flat"]=flat(report,res)
            report["timing"]=dict(train_seconds=res["training"][-1]["elapsed_s"],
                    train_peak_mib=res["training"][-1]["peak_mib"],
                    **{k:v for k,v in res["score"]["runtime"].items() if k!="forward_ms"})
            report["checkpoint_sha256"]=res["sha256"]
            data[arm][seed]=report
    return data,sources


def render(variants=None):
    variants=variants or {}
    data,sources=read_all(variants)
    flatrows={k:[r["flat"] for r in seeds.values()] for k,seeds in data.items()}
    desc={k:summarize(rows) for k,rows in flatrows.items()}
    tests={}
    for arm in list(data)[1:]:
        for parent in dict.fromkeys([variants.get(arm,"A"),"A"]):
            tests[arm+" vs "+parent]=decision(flatrows[arm],flatrows[parent])
    lines=["# Phase 6 · Development results","",MARK,"",
           "All outcomes are weak-label agreement. Means and sample SD weight five training seeds equally. Each seed uses the same 302 validation messages. Values are percentages unless identified as counts or timings. A dash means no denominator. All reference entities are unseen. The issue of human validity remains open.",""]
    def table(title,header,rows):
        lines.extend(["## "+title,"","| "+" | ".join(header)+" |","|"+"---|"*len(header)])
        for row in rows:
            require(len(row)==len(header),title)
            lines.append("| "+" | ".join(map(str,row))+" |")
        lines.append("")
    def metrics(title,names,arms):
        table(title,["Metric",*arms],[[n,*[ms(desc[k][n]["values"]) for k in arms]] for n in names])
    metrics("All messages and subgroups",list(desc["A"])[:13],data)
    metrics("Multi-intent stages and long messages",list(desc["A"])[13:],data)
    lines.append("Macro means supported intent classes. Slot and owned are typed micro-F1. Span ignores type. Single and multi use distinct task counts. Overall requires exact labeled segments and owned entities. Boundary uses whole segment spans, start uses positive token starts, given uses reference segments and segment_intent uses labeled predicted spans. Count means exact segment count. Multi_ara is multi-intent Arabizi exact match. Long covers all messages of at least 120 code points.\n")
    fields="intent macro arabizi jordanian slot slot_macro owned fp single multi overall".split()
    table("Per-seed scores",["Arm","Seed",*fields],
          ([k,s,*[pct(r["flat"][n]) for n in fields]] for k,seeds in data.items() for s,r in seeds.items()))
    def extremes():
        for k,values in desc.items():
            for n in fields:
                d=values[n]
                small,big=(",".join(map(str,d[t+"_seeds"]))+" · "+pct(d[t]) for t in ("min","max"))
                yield [k,n,*([big,small] if n=="fp" else [small,big])]
    table("Range across seeds",["Arm","Metric","Worst seed · value","Best seed · value"],extremes())
    fields2="multi single overall slot owned fp jordanian arabizi".split()
    table("Paired differences in points",["Change","Multi W/T/L",*fields2,"Failed screens"],
          ([k,f"{t['wins']}/{5-t['wins']-t['losses']}/{t['losses']}",
            *[ms(t["summary"][n]["values"]) for n in fields2],
            ", ".join(n for n,x in t["checks"].items() if not x) or "none"] for k,t in tests.items()))
    def grouped():
        for name in data["A"][42]["groups"]:
            if name in ("multi","none","single","all"):
                continue
            for arm,seeds in data.items():
                v=[r["groups"][name] for r in seeds.values()]
                c=v[0]["counts"]
                yield [name,arm,c["messages"],c["boundary_ref"],ms(x["intent"]["accuracy"] for x in v),
                       ms(x["intent"]["macro_supported"]["f1"] for x in v),
                       ms(x["scores"]["slot"]["f1"] if c["slot_ref"] else None for x in v),
                       ms(x["scores"]["owned"]["f1"] if c["slot_ref"] else None for x in v),
                       ms(x["exact"] for x in v)]
    table("By distinct task count, character length, dialect and style",["Group","Arm","N","Segments","Intent micro","Macro","Slot","Owned","Exact"],grouped())
    lines.append("Short is below 60 Unicode characters, medium 60–119, long 120 or more. The multi prefix restricts the group to the 113 multi-intent messages. No support for three or more distinct tasks. No eligible Syrian, Palestinian, Lebanese, Egyptian, Gulf or mixed dialect validation references. Unknown and not_applicable report downstream scores only.\n")
    for g in ("all","multi"):
        classes=data["A"][42]["groups"][g]["intent"]["per_class"]
        table("Reference segment intent F1 · "+g,["Intent","Support",*BASE_NAMES],
            ([n,m["support"],*[ms(r["groups"][g]["intent"]["per_class"][n]["f1"]
                              for r in data[k].values()) if m["support"] else "—" for k in BASE_NAMES]]
              for n,m in classes.items()))
        def entities():
            for name in SLOTS:
                for k,seeds in data.items():
                    v=[r["groups"][g]["slots"][name] for r in seeds.values()]
                    yield [name,k,v[0]["support"],ms((x["tp"] for x in v),1),
                           *[ms(x[n] for x in v) for n in ("precision","recall","f1","boundary_recall","fp_share","owner_given_hit","owned_f1")]]
        table("Unseen entity extraction · "+g,["Type","Arm","N","Exact TP count","P","R","Exact F1","Span recall","FP share","Owner given TP","Owned F1"],entities())
    lines.append("Exact TP requires correct type and both original character endpoints. Span recall checks only endpoints for references of that class. Owner given TP is conditional on exact hits. If any seed has no denominator the mean is omitted. Per-seed counts remain available. Precision uses zero for no predictions, following Phase 5. Decoding interventions leave intent unchanged.\n")
    def stages():
        for k,seeds in data.items():
            v=[r["groups"]["multi"]["counts"] for r in seeds.values()]
            yield [k,*[ms((x[n] for x in v),1) for n in
                       ("boundary_pred","count_exact","boundary_exact","intent_hits","task_set","intent_exact","entity_exact","link_exact","complete","ownership_errors","null_predictions")]]
    table("Multi-intent counts per seed",["Arm","Pred seg","Count EM","Boundary EM","Correct intent segments","Task sets","Joint intents","Entity sets","Link sets","Complete","Bad owner on TP","Pred null"],stages())
    table("Overlapping taxonomy · messages out of 113",["Event",*data],
          ([f,*[ms((r["taxonomy"][f] for r in seeds.values()),1) for seeds in data.values()]] for f in FLAGS))
    table("Reference window probe · segment counts out of 265",["Metric",*BASE_NAMES],
          ([n,*[ms((r["context"][n] for r in data[k].values()),1) for k in BASE_NAMES]] for n in data["A"][42]["context"]))
    lines.append("Probe counts compare isolated reference segments with their full-message counterparts under fixed reference boundaries. Loss means the isolated prediction alone matched. Gain means only the full context matched. Joint requires the correct intent and typed span set. Probe-only taxonomy flags are inherited from the parent by decoder variants.\n")
    def times():
        for k in BASE_NAMES:
            cells=list(data[k].values())
            for x in cells:
                t=x["timing"]
                yield [k,x["seed"],*[f"{t[n]:.2f}" for n in fields3]]
            yield [k,"mean ± SD",*[ms((x["timing"][n] for x in cells),1) for n in fields3]]
    fields3=["train_seconds","train_peak_mib","median_ms","p95_ms","median_with_decoding_ms","peak_allocated_mib","peak_reserved_mib"]
    table("Training and evaluation resources",["Arm","Seed",*fields3],times())
    table("Weights · SHA-256",["Arm","Seed","SHA-256"],([k,s,r["checkpoint_sha256"]] for k in BASE_NAMES for s,r in data[k].items()))
    with (HERE/"TABLES.md").open("x",encoding="utf8") as f:
        f.write("\n".join(lines))
    metrics_dir=HERE/"metrics"
    metrics_dir.mkdir(exist_ok=True)
    for k,seeds in data.items():
        for seed,r in seeds.items():
            save(metrics_dir/f"{k}-{seed}.json",**{n:v for n,v in r.items() if n!="designation"})
    save(HERE/"summary.json",arms=desc,contrasts=tests,parents=variants,units="fractions",sd="sample")
    return desc,tests
