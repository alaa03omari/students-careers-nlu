"""Build an offline, reproducible human-review queue for existing drafts."""

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path, PureWindowsPath

from src.data.generation.config import INTENTS, LANGUAGE_COUNTS
from src.data.review.automated_review_schema import AutomatedReviewResult
from src.data.validate_drafts import (
    ComparisonType,
    _duplicate_id_groups,
    _duplicate_message_groups,
    _record_locations,
    _train_validation_leakage,
    audit_drafts,
)


ROOT = Path(__file__).resolve().parents[3]
SEED = 42
BATCH_SIZE = 100
LOW_RISK_PER_BATCH = 20
VERSION = 1


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_jsonl(path: Path):
    data = path.read_bytes()
    rows = []
    # Match the universal-newline handling used by the benchmark reviewer.
    for line_number, line in enumerate(data.decode("utf-8").splitlines(keepends=True), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record, dict):
            raise ValueError(f"{path}:{line_number}: expected an object")
        raw_line = line.replace("\r\n", "\n").replace("\r", "\n")
        rows.append((line_number, raw_line, record))
    return data, rows


def _check_splits(rows, name):
    for line, _, record in rows:
        if record.get("split") not in {"train", "validation"}:
            raise ValueError(f"{name}:{line}: only train/validation records are permitted")


def _audit_signals(root, draft_rows, approved_rows):
    audit = audit_drafts(
        root / "data" / "drafts" / "generated_drafts.jsonl",
        root / "data" / "raw" / "dataset.jsonl",
    )
    signals = defaultdict(set)
    grouped_categories = {
        "duplicate_id", "duplicate_message_internal",
        "duplicate_message_approved", "train_validation_leakage",
    }
    for category, errors in audit["errors_by_category"].items():
        for line, message in errors:
            if line == 0 or category in {"json", "approved_data", "protected_test"}:
                raise ValueError(f"Cannot safely audit inputs: {category}: {message}")
            if category not in grouped_categories:
                signals[line].add("validation:" + category)

    drafts = [(line, record) for line, _, record in draft_rows]
    approved = [(line, record) for line, _, record in approved_rows]
    for _, lines in _duplicate_message_groups(drafts):
        for line in lines:
            signals[line].add("validation:duplicate_message_internal")
    for _, lines in _duplicate_id_groups(drafts):
        for line in lines:
            signals[line].add("validation:duplicate_id")
    approved_locations = _record_locations(approved)
    for message, entries in _record_locations(drafts).items():
        if message in approved_locations:
            for line, _ in entries:
                signals[line].add("validation:duplicate_message_approved")
    draft_lines = {line for line, _ in drafts}
    for _, locations in _train_validation_leakage(drafts, approved):
        for entries in locations.values():
            for source, line in entries:
                if source == "draft" and line in draft_lines:
                    signals[line].add("validation:train_validation_leakage")
    return signals, audit


def _load_automated(root, source_bytes, rows):
    directory = root / "data" / "review" / "automated"
    manifest_path = directory / "benchmark_manifest.json"
    results_path = directory / "benchmark_results.jsonl"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get("status") != "COMPLETED" or manifest.get("source_sha256") != _digest(source_bytes):
        raise ValueError("Automated benchmark manifest is incomplete or does not match drafts")
    result_bytes, result_rows = _read_jsonl(results_path)
    if len(result_rows) != manifest.get("benchmark_record_count"):
        raise ValueError("Automated benchmark result count does not match its manifest")
    by_line = {line: raw for line, raw, _ in rows}
    results = {}
    for _, _, raw_result in result_rows:
        result = AutomatedReviewResult.model_validate(raw_result)
        line = result.source_line
        if (line in results or line not in by_line
                or result.source_sha256 != _digest(by_line[line].encode("utf-8"))
                or PureWindowsPath(result.source_file).name != "generated_drafts.jsonl"
                or result.record_id != f"draft_line_{line}"
                or not result.json_valid):
            raise ValueError(f"Automated result has invalid provenance at draft line {line}")
        results[line] = result.model_dump(mode="json")
    return results, manifest_bytes, result_bytes


def _load_prior_reviews(root, rows):
    path = root / "data" / "review" / "review_sample.jsonl"
    data, reviews = _read_jsonl(path)
    drafts = defaultdict(list)
    for line, _, record in rows:
        drafts[json.dumps(record, sort_keys=True, ensure_ascii=False)].append(line)
    prior = defaultdict(list)
    unmatched = []
    for _, _, item in reviews:
        if item.get("source_file") != "generated_drafts.jsonl":
            raise ValueError("Unexpected source in existing human review")
        key = json.dumps(item["record"], sort_keys=True, ensure_ascii=False)
        matches = drafts.get(key, [])
        if len(matches) != 1:
            unmatched.append(item["review_id"])
            continue
        prior[matches[0]].append({
            "review_id": item["review_id"],
            "status": item["review"]["status"],
            "historical_source_line": item["source_line"],
        })
    return prior, data, unmatched


def _categories(record):
    values = {("intent", record.get("intent")), ("language", record.get("language")),
              ("split", record.get("split"))}
    if record.get("intent") == "compare_paths":
        values.add(("comparison_type", record.get("comparison_type")))
    return values


def _stratum(item):
    record = item["record"]
    return (record.get("intent") or "", record.get("language") or "",
            record.get("comparison_type") or "", record.get("split") or "")


def _order_batches(items, seed=SEED, batch_size=BATCH_SIZE, low_quota=LOW_RISK_PER_BATCH):
    if batch_size <= 0 or not 0 <= low_quota <= batch_size:
        raise ValueError("Invalid batch size or low-risk quota")
    rng = random.Random(seed)
    remaining = list(items)
    rng.shuffle(remaining)
    for index, item in enumerate(remaining):
        item["_tie"] = index
    expected = ({("intent", value) for value in INTENTS}
                | {("language", value) for value in LANGUAGE_COUNTS}
                | {("comparison_type", value.value) for value in ComparisonType}
                | {("split", "train"), ("split", "validation")})
    available = set().union(*(_categories(item["record"]) for item in remaining)) if remaining else set()
    missing = expected - available
    if missing:
        raise ValueError(f"Drafts cannot cover required categories: {sorted(missing)}")
    batches = []
    while remaining:
        batch = []
        if not batches:
            uncovered = set(expected)
            while uncovered:
                candidate = max(
                    remaining,
                    key=lambda item: (len(_categories(item["record"]) & uncovered),
                                      item["risk_score"], -item["_tie"]),
                )
                if len(batch) == batch_size:
                    raise ValueError("Batch size is too small to guarantee coverage")
                uncovered -= _categories(candidate["record"])
                batch.append(candidate)
                remaining.remove(candidate)

        # Round-robin low-risk strata avoids treating unassessed drafts as approved.
        groups = defaultdict(list)
        for item in remaining:
            if item["risk_score"] == 0:
                groups[_stratum(item)].append(item)
        keys = sorted(groups)
        rng.shuffle(keys)
        low_needed = max(0, low_quota - sum(item["risk_score"] == 0 for item in batch))
        while low_needed and keys and len(batch) < batch_size:
            next_keys = []
            for key in keys:
                if not low_needed or len(batch) == batch_size:
                    break
                item = groups[key].pop()
                batch.append(item)
                remaining.remove(item)
                low_needed -= 1
                if groups[key]:
                    next_keys.append(key)
            keys = next_keys

        remaining.sort(key=lambda item: (-item["risk_score"], item["_tie"]))
        take = min(batch_size - len(batch), len(remaining))
        batch.extend(remaining[:take])
        del remaining[:take]
        batch.sort(key=lambda item: (-item["risk_score"], item["_tie"]))
        batches.append(batch)
    for batch in batches:
        for item in batch:
            del item["_tie"]
    return batches


def create_review_plan(root=ROOT, output_name="risk_based_20261219", seed=SEED):
    root = Path(root).resolve()
    if not output_name or Path(output_name).name != output_name or output_name in {".", ".."}:
        raise ValueError("Output must be a single new directory name")
    output = root / "data" / "review" / output_name
    protected_dir = (root / "data" / "test").resolve()
    paths = [
        root / "data" / "drafts" / "generated_drafts.jsonl",
        root / "data" / "raw" / "dataset.jsonl",
        root / "data" / "review" / "automated" / "benchmark_manifest.json",
        root / "data" / "review" / "automated" / "benchmark_results.jsonl",
        root / "data" / "review" / "review_sample.jsonl",
        output,
    ]
    if any(path.resolve().is_relative_to(protected_dir) for path in paths):
        raise ValueError("Review inputs and outputs must not resolve inside protected test data")
    if output.exists():
        raise FileExistsError(f"Review output already exists: {output}")

    draft_path, approved_path = paths[:2]
    source_bytes, rows = _read_jsonl(draft_path)
    approved_bytes, approved = _read_jsonl(approved_path)
    _check_splits(rows, "drafts")
    _check_splits(approved, "approved")
    signals, audit = _audit_signals(root, rows, approved)
    automated, manifest_bytes, result_bytes = _load_automated(root, source_bytes, rows)
    prior, prior_bytes, unmatched = _load_prior_reviews(root, rows)

    items = []
    for line, raw, record in rows:
        reasons = sorted(signals.get(line, set()))
        if any(review["status"] in {"needs_revision", "rejected"}
               for review in prior.get(line, [])):
            reasons.append("human:previous_needs_attention")
        automated_result = automated.get(line)
        if automated_result:
            reasons.extend("disagreement:" + name for name, flag
                           in automated_result["disagreements"].items() if flag)
            if automated_result["recommendation"] != "machine_review_pass":
                reasons.append("automated:" + automated_result["recommendation"])
        score = sum(100 if reason.startswith(("validation:", "human:")) else
                    20 if reason.startswith("disagreement:") else 5
                    for reason in reasons)
        items.append({
            "source_line": line,
            "source_sha256": _digest(raw.encode("utf-8")),
            "record": record,
            "risk_score": score,
            "risk_reasons": reasons,
            "automated_review": automated_result,
            "prior_human_reviews": prior.get(line, []),
        })
    batches = _order_batches(items, seed)
    plan = []
    human_reviews = []
    for batch_number, batch in enumerate(batches, 1):
        for item in batch:
            item["batch"] = batch_number
            item["review_id"] = f"draft_line_{item['source_line']}"
            plan.append(item)
            human_reviews.append({
                "review_id": item["review_id"],
                "source_sha256": item["source_sha256"],
                "status": "pending",
                "reviewer": None,
                "intent_correct": None,
                "slots_correct": None,
                "entity_boundaries_correct": None,
                "language_correct": None,
                "naturalness_ok": None,
                "corrected_intent": None,
                "corrected_slots": None,
                "rejection_reason": None,
                "notes": "",
            })
    provenance = {
        "data/drafts/generated_drafts.jsonl": _digest(source_bytes),
        "data/raw/dataset.jsonl": _digest(approved_bytes),
        "data/review/automated/benchmark_manifest.json": _digest(manifest_bytes),
        "data/review/automated/benchmark_results.jsonl": _digest(result_bytes),
        "data/review/review_sample.jsonl": _digest(prior_bytes),
    }
    for relative, digest in provenance.items():
        if _digest((root / Path(relative)).read_bytes()) != digest:
            raise RuntimeError(f"Input changed during planning: {relative}")
    manifest = {
        "version": VERSION,
        "seed": seed,
        "batch_size": BATCH_SIZE,
        "low_risk_per_batch": LOW_RISK_PER_BATCH,
        "source_sha256": provenance,
        "draft_count": len(rows),
        "deterministic_invalid_count": audit["invalid_records"],
        "automated_result_count": len(automated),
        "matched_historical_reviews": sum(len(reviews) for reviews in prior.values()),
        "unmatched_historical_review_ids": unmatched,
        "high_risk_count": sum(item["risk_score"] > 0 for item in plan),
        "low_risk_count": sum(item["risk_score"] == 0 for item in plan),
        "batch_sizes": [len(batch) for batch in batches],
        "first_batch_coverage": {
            key: sorted({item["record"].get(key) for item in batches[0]
                         if item["record"].get(key) is not None})
            for key in ("intent", "language", "comparison_type", "split")
        },
        "risk_reason_counts": dict(sorted(Counter(
            reason for item in plan for reason in item["risk_reasons"]
        ).items())),
    }
    output.mkdir()
    for name, contents in (
        ("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"),
        ("plan.jsonl", "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in plan)),
        ("human_reviews.jsonl", "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in human_reviews)),
    ):
        with (output / name).open("x", encoding="utf-8", newline="\n") as file:
            file.write(contents)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-name", default="risk_based_20261219")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    manifest = create_review_plan(output_name=args.output_name, seed=args.seed)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
