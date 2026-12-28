"""Generate an aggregate-only Markdown appendix for each completed run."""
import sys
import re
from .dataset import HERE, MARK, read, require, verify


def pct(x):
    return "—" if x is None else f"{x:.2%}"


def make(name):
    require(re.fullmatch(r"experimental_weakly_supervised_not_approved_\d{8}T\d{6}Z",name),"Invalid run")
    folder = HERE/"runs"/name
    a = read(folder/"agreement.json")
    require(a["baseline_replay_exact"] and a["designation"]==MARK,"Unverified comparison")
    lines = ["# Paired development diagnostics", "", f"**{MARK}**", "", name, "",
             "All percentages measure agreement with proposed labels. The two evaluation sets are separate. "
             "Rows overlap. Dialect agreement excludes unknown and inapplicable reference labels. "
             "Intent and act agreement use the reference segments. Joint intent F1 requires predicted segment boundaries. "
             "Task excludes no_task. Entity and owner F1 use constrained decoding. A dash means no eligible reference.", ""]
    for split in ("validation","challenge"):
        lines.extend([f"## {split.title()}","",
            "| Slice | Model | Messages | Segments | Intent | Task | Joint intent F1 | Act | Dialect | Entity F1 | Owner F1 | Fully matched¹ |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        arms = a["arms"]
        for key in arms["phase3"][split]["slices"]:
            for model,arm in arms.items():
                row = arm[split]["slices"][key]
                m,c = row["metrics"],row["counts"]
                parts = [key,model,str(c["messages"]),str(c["segments"]),pct(m["intent"]),pct(m["task"]),
                         pct(m["intent_joint"]["f1"]),pct(m["act"]),pct(m["dialect"]),pct(m["constrained"]["f1"]),
                         pct(m["constrained_owner"]["f1"]),str(c["message_exact"])]
                lines.append("| "+" | ".join(parts)+" |")
        lines.extend(["","¹ Number of messages with every segment intent and boundary and every typed, owned slot correct. "
                      "Act and dialect are measured separately.","",
                      "### Exact entity micro scores","",
                      "| Model | Decoder | TP | Predictions | Reference | Precision | Recall | F1 | Owner F1 | Edge spaces |",
                      "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for model,arm in arms.items():
            row = arm[split]["slices"]["all"]
            for key in ("raw","repaired","constrained"):
                m = row["metrics"][key]
                owner = row["metrics"][key+"_owner"]
                lines.append(f'| {model} | {key} | {m["tp"]} | {m["predicted"]} | {m["support"]} | '
                             f'{pct(m["precision"])} | {pct(m["recall"])} | {pct(m["f1"])} | '
                             f'{pct(owner["f1"])} | {row["counts"][key+"_edge_space"]} |')
        lines.append("")
    verify()
    with (folder/"TABLES.md").open("x",encoding="utf8") as f:
        f.write("\n".join(lines))


if __name__=="__main__":
    make(sys.argv[1])
