"""Post-freeze diagnostic of joint failures using only original validation IDs."""
from collections import Counter
import json
import sys
from .data import directory, partition, require, ARMS, save, digest, read


def analyze(run):
    frozen = read(run/"decision.json")
    path = run/"message_diagnostics.jsonl"
    require(digest(path)==frozen["evidence"][path.name],"Evidence mismatch")
    ref = {r["id"]:r for r in partition("validation")}
    result = {}
    records = [json.loads(r) for r in path.read_text("utf8").splitlines()]
    for arm in ARMS:
        rows = [r for r in records if r["arm"]==arm and "multi_intent" in r["slices"]]
        require(len(rows)==113 and all("boundary" not in r["errors"] for r in rows),"Predicted alignment required")
        groups = {}
        for r in rows:
            src = ref[r["id"]]
            actual = {s["segment_id"]:s["intent"] for s in src["segments"]}
            pred = actual.copy()
            for diff in r["intent_errors"]:
                require(actual[diff["segment"]]==diff["ref"],"Intent disagreement")
                pred[diff["segment"]] = diff["pred"]
            gold_set,guess_set = (set(v.values())-{"no_task"} for v in (actual,pred))
            for key in ("all","slots_"+str(len(src["slots"])),"segments_"+str(len(src["segments"])),
                        "style_"+src["orthography"]):
                g = groups.setdefault(key,Counter())
                g.update(messages=1,task_set_exact=int(gold_set==guess_set),
                         task_set_collapsed=int(len(guess_set)<2),
                         all_intents_exact=int(not r["intent_errors"]),
                         missing=len(r["missing"]),extra=len(r["extra"]),
                         link_set_exact=int(not (r["missing"] or r["extra"] or r["wrong_owner"])),
                         complete=int(r["full"]))
        result[arm] = groups
    save(run/"reliability.json",groups=result,decision_sha256=digest(run/"decision.json"))
    for key in result["A"]:
        print(key,result["A"][key]["messages"],[tuple(g[key][x] for x in ("task_set_exact","task_set_collapsed",
              "all_intents_exact","link_set_exact","complete")) for g in result.values()])


if __name__=="__main__":
    analyze(directory(sys.argv[1]))
