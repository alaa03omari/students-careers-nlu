"""Rebuild the public aggregate snapshot from local, authorized development evidence."""
import json
from statistics import mean

from src.evaluation.submission import ROOT, replay, require

TARGET = ROOT / "frontend/src/results.json"


def snapshot():
    _, _, scores, _ = replay()
    legacy = []
    for model, row in scores["original"].items():
        counts = row["slot_counts"]
        tp = counts["true_positives"] if counts else None
        legacy.append(dict(
            model=model, accuracy=row["accuracy"], macro=row["macro_f1"],
            precision=tp / (tp + counts["false_positives"]) if tp is not None else None,
            recall=tp / (tp + counts["false_negatives"]) if tp is not None else None,
            slot=row["slot_f1"], full=row["full_message_accuracy"], oos=row["out_of_scope_recall"],
            p50=row["latency_ms"]["p50"], p95=row["latency_ms"]["p95"], failures=row["failure_count"]))
    root = ROOT / "experiments/phase6"
    summary = json.loads((root / "summary.json").read_bytes())["arms"]["F"]
    rows = []
    for seed in (42, 73, 101, 137, 211):
        run = json.loads((root / f"metrics/F-{seed}.json").read_bytes())
        group = run["groups"]["all"]
        require(run["parent"] == "C" and run["arm"] == "F" and run["seed"] == seed
                and group["counts"]["messages"] == 302 and group["counts"]["joint_ref"] == 543
                and run["groups"]["multi"]["counts"]["messages"] == 113, "Unexpected development run")
        rows.append({**{k: run["flat"][k] for k in ("intent","macro","slot","overall","multi","act","span")},
                     "precision": group["scores"]["slot"]["precision"],
                     "recall": group["scores"]["slot"]["recall"],
                     "oos": group["intent"]["per_class"]["out_of_scope"]["recall"],
                     "dialect": group["dialect"], "spurious": run["taxonomy"]["hallucination"]})
    averages = {key: mean(r[key] for r in rows) for key in rows[0]}
    for key, value in averages.items():
        if key in summary:
            require(abs(value - summary[key]["mean"]) < 1e-10, "Seed mean drift")
    return {"legacy": legacy, "marbert": averages}


if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    output = snapshot()
    if cli.parse_args().write:
        TARGET.write_text(json.dumps(output, indent=2) + "\n", encoding="utf8")
    require(json.loads(TARGET.read_bytes()) == output, "Public snapshot differs")
    print("Verified legacy replay and five development seeds.")
