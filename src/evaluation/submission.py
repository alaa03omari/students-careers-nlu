"""Read-only replay of a single authorized historical weak-validation run. No model calls."""
import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from src.data.validate_dataset import DatasetRecord
from src.evaluation.compare_fewshot_intents import select_examples
from src.evaluation.compare_intents import _remediation_validation, LABELS
from src.evaluation.unified_metrics import error_analysis, score_system, validate_paired_rows
from src.models.arabert_weak_data import CANDIDATE_DIRECTORY, EXPERIMENTAL_SCOPE

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "reports/unified_evaluation/unified-weak-val-20261219T154315Z"
DATA = ROOT / "data/processed" / CANDIDATE_DIRECTORY
SUPPORT = {"arabert": True, "qwen_zero_shot": True, "qwen_few_shot": False}
NAMES = {"arabert": "AraBERT", "qwen_zero_shot": "Qwen zero-shot", "qwen_few_shot": "Qwen few-shot"}
HASHES = {
    "report.json": "d04cd1ea23adbf1286c3717e6a4dd6e035b5bfb10f6cc37ffb21e467efa652b1",
    "predictions.jsonl": "5f3e8602fa74c8e7335700da65678a5c15d5651a77b2a3e816ce4cd5af1b3a8a",
    "error_analysis.jsonl": "34473efd183afc1df198dd647d895302a0506382a1fff13bc81da161b79ae238",
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def checked(path, digest):
    require(path.resolve() == path, "Redirected source")
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == digest, f"Source drift in {path.name}")
    return data


def paired(records, rows):
    require(set(rows) == set(SUPPORT), "Expected exactly three systems")
    validate_paired_rows(records, rows)
    for name, track in rows.items():
        for record, row in zip(records, track, strict=True):
            require(row["metrics_scope"] == EXPERIMENTAL_SCOPE and record.split.value == "validation",
                    "Weak validation only")
            require(row["language"] == record.language.value and
                    row["gold"]["slots"] == [s.model_dump(mode="json") for s in record.slots],
                    "Changed reference annotations")
            ms = row["latency_ms"]
            require(math.isfinite(ms) and ms >= 0 and row["latency_scope"] ==
                    ("intent_and_slots" if SUPPORT[name] else "intent_only"), "Invalid latency")
    return {name: score_system(rows[name], supported) for name, supported in SUPPORT.items()}


def replay():
    report = json.loads(checked(RUN / "report.json", HASHES["report.json"]))
    require(report["status"] == "completed" and report["metrics_scope"] == EXPERIMENTAL_SCOPE,
            "Wrong report")
    info = report["validation"]
    manifest = json.loads(checked(DATA / "manifest.json", info["manifest_sha256"]))
    hashes = {"train.jsonl": report["train_sha256"], "validation.jsonl": info["validation_sha256"]}
    sets = {}
    for filename, digest in hashes.items():
        require(manifest["output_sha256"][filename] == digest, "Manifest drift")
        part = filename.split(".")[0]
        sets[part] = [DatasetRecord.model_validate_json(line)
                      for line in checked(DATA / filename, digest).splitlines()]
        require(all(r.split.value == part for r in sets[part]), "Wrong split")
    train, val = sets["train"], sets["validation"]
    require(len(train) == 1272 and len(val) == report["record_count"] == 251 and
            [r.id for r in val] == info["record_ids"], "Source size or order changed")
    require(len({r.id for r in train + val}) == len({r.normalized_text.casefold() for r in train + val})
            == len(train + val), "Exact duplicate")
    demos = report["prompt_configuration"]["qwen_few_shot"]["demonstrations"]
    for r, d in zip(select_examples(train, val), demos, strict=True):
        require((r.id, r.normalized_text, r.intent.value, "train", "train") ==
                tuple(d[k] for k in ("id", "normalized_text", "intent", "split", "original_split")),
                "Demonstration mismatch")
    reduced, meta = _remediation_validation(ROOT, train + val, {"input_sha256": hashes})
    raw = defaultdict(list)
    for line in checked(RUN / "predictions.jsonl", HASHES["predictions.jsonl"]).splitlines():
        row = json.loads(line)
        raw[row["system"]].append(row)
    original = paired(val, raw)
    errors = []
    for name, metrics in original.items():
        require(all(report["systems"][name][k] == v for k, v in metrics.items()), "Metric drift")
        errors.extend(error_analysis(raw[name], SUPPORT[name]))
    archived = checked(RUN / "error_analysis.jsonl", HASHES["error_analysis.jsonl"])
    require(errors == list(map(json.loads, archived.splitlines())), "Error log drift")
    keep = {r.id for r in reduced}
    subset = {k: [row for row in track if row["id"] in keep] for k, track in raw.items()}
    scores = paired(reduced, subset)
    return val, subset, {"original": original, "sensitivity": scores}, meta


def percent(value):
    return "N/A" if value is None else f"{value:.2%}"


def table(scores, meta):
    lines = ["# Paired weak-validation replay", "",
             "**Experimental / Weakly Supervised / Not Approved**", "",
             "Historical predictions only. No new inference or independent human evaluation.",
             "All three systems share ordered validation IDs and reference labels within each panel.",
             "The 249-row panel removes two known same-request overlaps after checkpoint selection.",
             "It reuses timings and predictions from the original 251-row run.", ""]
    for panel, title in (("original", "Recorded run · 251 messages"),
                         ("sensitivity", "Overlap sensitivity · 249 messages")):
        lines += ["## " + title, "",
                  "| Track | Intent accuracy | Macro F1 | Slot F1 | Full match | OOS recall | p50 ms | p95 ms | Failed |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for name, m in scores[panel].items():
            vals = [percent(m[k]) for k in ("accuracy", "macro_f1", "slot_f1",
                                             "full_message_accuracy", "out_of_scope_recall")]
            vals += [f"{m['latency_ms'][k]:.2f}" for k in ("p50", "p95")]
            lines.append("| " + " | ".join([NAMES[name], *vals, str(m["failure_count"])]) + " |")
        lines += ["", "OOS support = " + str(scores[panel]["arabert"]["support_by_intent"]["out_of_scope"]) + ".", ""]
    lines += [
        "## Interpretation", "",
        "Macro F1 averages all 12 intent classes equally. Slot F1 pools exact normalized type/value pairs "
        "with multiplicity per message. It does not score offsets or owners. A full match requires a successful "
        "response, correct intent and the entire slot multiset. Failures count as incorrect, with no predicted "
        "slots. Few-shot is intent-only, so slot and full scores are unavailable.",
        "", "The wall-clock timer starts after common normalization. It covers prediction, local transport "
        "for Qwen, response checks and failures. One warm-up per system and model setup are excluded. "
        "p50 is the median and p95 the sorted observation at one-based rank ceil(0.95 × n). "
        "The historical AraBERT run used CPU. The Ollama model was qwen3.5:4b. The prompts and task "
        "scopes differ. These timings cannot measure the current multi-segment interface.",
        "", "All 251 references were unreviewed AI labels. Qwen participated in drafting. "
        "AraBERT used validation for checkpoint selection. Neither panel establishes human accuracy.",
        "", "## Source checks", "", "Run directory " + str(RUN.relative_to(ROOT).as_posix()), "",
        *[f"- {k} · {v}" for k, v in HASHES.items()],
        "- Original validation · " + meta["original_validation_sha256"],
        "- Derived validation · " + meta["validation_sha256"], "",
        "The replay checks both source partitions, eight training demonstrations, three ordered prediction "
        "streams, every archived score field produced by the shared scorer and all 494 archived error entries. "
        "It never sends a prompt, reruns training or accesses protected examples."]
    return "\n".join(lines) + "\n"


def category(error):
    if "prediction_failed" in error["reasons"]:
        return "Rejected output"
    if "intent_mismatch" in error["reasons"]:
        return "Intent and slots" if "slot_mismatch" in error["reasons"] else "Intent only"
    if error["missing_slots"] and error["extra_slots"]:
        return "Slot substitutions"
    return "Missing slots" if error["missing_slots"] else "Extra slots"


def describe(slots):
    return ", ".join(f"{s['name']} = {s['value']}" + (f" ×{s['count']}" if s["count"] > 1 else "")
                     for s in slots)


def examples(val, subset):
    index = {r.id: (i, r.text) for i, r in enumerate(val, 1)}
    lines = ["# Recorded validation disagreements", "", "**Experimental / Weakly Supervised / Not Approved**",
             "", "Each example comes from the 249-message overlap sensitivity panel. Numbers refer to "
             "one-based lines in the original validation.jsonl. These are generated, unreviewed messages. "
             "A disagreement may reflect an incorrect reference. No explanation assumes an unseen model rationale.",
             "", "Selection takes the next unused row per category in alphabetical rotation, stopping at 20 "
             "per system. Counts describe the entire panel. The sample illustrates diversity, not prevalence. "
             "Slots are compared by normalized type and value. Missing and extra entries describe the difference "
             "relative to the weak reference. A substitution can reflect a wrong type or a changed span.",
             "", "Use the [replay table](RESULTS.md) for source fingerprints and scoring rules."]
    for name in SUPPORT:
        errors = error_analysis(subset[name], SUPPORT[name])
        groups = defaultdict(list)
        for err in errors:
            groups[category(err)].append(err)
        chosen = Counter()
        while sum(chosen.values()) < min(20, len(errors)):
            for kind in sorted(groups):
                if chosen[kind] < len(groups[kind]) and sum(chosen.values()) < 20:
                    chosen[kind] += 1
        lines += ["", f"## {NAMES[name]} · {len(errors)} disagreements · {sum(chosen.values())} shown"]
        for kind in sorted(groups):
            lines += ["", f"### {kind} · {len(groups[kind])} total"]
            for err in groups[kind][:chosen[kind]]:
                n, text = index[err["id"]]
                reason = []
                if err["error"]:
                    reason.append("The saved response failed validation. No usable prediction survived. "
                                  "The archive does not identify the failing field.")
                elif "intent_mismatch" in err["reasons"]:
                    reason.append("Predicted " + err["predicted_intent"] + ".")
                else:
                    reason.append("Intent matched.")
                if not err["error"]:
                    for key, label in (("missing_slots", "Missing"), ("extra_slots", "Extra")):
                        if err[key]:
                            reason.append(label + " " + describe(err[key]) + ".")
                lines += ["", f"**Validation line {n}** · {err['language']} · expected {err['gold_intent']}",
                          "", "> " + text.replace("\n", "\n> "), "", " ".join(reason)]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare both delivered Markdown files byte for byte")
    args = parser.parse_args()
    val, subset, scores, meta = replay()
    results = table(scores, meta)
    if args.check:
        for file, body in (("RESULTS.md", results), ("ERROR_ANALYSIS.md", examples(val, subset))):
            require((ROOT / "reports/submission" / file).read_bytes() == body.encode("utf8"), file)
        print("Verified both submission files.")
    print(results)


if __name__ == "__main__":
    main()
