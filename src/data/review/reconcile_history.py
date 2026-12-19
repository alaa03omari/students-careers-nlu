"""Reconcile previously unmatched human reviews without modifying decisions."""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from src.data.review.risk_review import ROOT, _check_splits, _digest, _read_jsonl


SNAPSHOTS = (
    "generated_drafts_before_comparison_type.jsonl",
    "generated_drafts_before_day4_fixes_20261217_180206.jsonl",
    "generated_drafts_before_reconciliation_20261217_181711.jsonl",
)


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _record_hash(record):
    return _digest(_canonical(record).encode("utf-8"))


def _usable_key(key, value):
    if not isinstance(value, str) or not value.strip():
        return False
    if key == "id" and (
        value.isdecimal() or re.search(r"(?:^|[_-])line[_-]?\d+$", value, re.IGNORECASE)
    ):
        return False
    return True


def _index(rows):
    indexes = {"record": defaultdict(list), "id": defaultdict(list), "text": defaultdict(list)}
    for line, _, record in rows:
        indexes["record"][_canonical(record)].append((line, record))
        for key in ("id", "text"):
            value = record.get(key)
            if _usable_key(key, value):
                indexes[key][value].append((line, record))
    return indexes


def _differences(historical, current):
    differences = {}
    for field in sorted(historical.keys() | current.keys()):
        before = {"present": field in historical}
        after = {"present": field in current}
        if field in historical:
            before["value"] = historical[field]
        if field in current:
            after["value"] = current[field]
        if _canonical(before) != _canonical(after):
            differences[field] = {"historical": before, "current": after}
    return differences


def match_record(record, indexes):
    """Return unique identical matches, candidates, or explicit ambiguity."""
    exact = indexes["record"].get(_canonical(record), [])
    if exact:
        candidates = exact
        method = "full_record"
    else:
        found = {}
        for key in ("id", "text"):
            value = record.get(key)
            if _usable_key(key, value):
                for line, candidate in indexes[key].get(value, []):
                    if line not in found:
                        found[line] = {"record": candidate, "methods": []}
                    found[line]["methods"].append(key)
        candidates = [(line, item["record"]) for line, item in sorted(found.items())]
        method = None
    details = []
    for line, candidate in candidates:
        details.append({
            "source_line": line,
            "record_sha256": _record_hash(candidate),
            "matching_fields": [method] if method else found[line]["methods"],
            "differences": _differences(record, candidate),
        })
    if len(candidates) > 1:
        status = "ambiguous"
    elif not candidates:
        status = "unmatched"
    elif exact:
        status = "matched_identical"
    else:
        status = "nonidentical_candidate"
    return status, details


def reconcile(root=ROOT, output_name="historical_reconciliation_20261219.json"):
    root = Path(root).resolve()
    if not output_name or Path(output_name).name != output_name or output_name in {".", ".."}:
        raise ValueError("Output must be a single new file name")
    review_dir = root / "data" / "review"
    manifest_path = review_dir / "risk_based_20261219" / "manifest.json"
    historical_path = review_dir / "review_sample.jsonl"
    drafts_path = root / "data" / "drafts" / "generated_drafts.jsonl"
    snapshot_paths = [root / "data" / "backups" / name for name in SNAPSHOTS]
    output = review_dir / output_name
    protected_dir = (root / "data" / "test").resolve()
    paths = [manifest_path, historical_path, drafts_path, *snapshot_paths, output]
    if any(path.resolve().is_relative_to(protected_dir) for path in paths):
        raise ValueError("Reconciliation paths must not resolve inside protected test data")
    if output.exists():
        raise FileExistsError(f"Reconciliation report already exists: {output}")

    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    historical_bytes, historical = _read_jsonl(historical_path)
    draft_bytes, drafts = _read_jsonl(drafts_path)
    _check_splits(drafts, "drafts")
    expected_hashes = manifest["source_sha256"]
    if (_digest(historical_bytes) != expected_hashes["data/review/review_sample.jsonl"]
            or _digest(draft_bytes) != expected_hashes["data/drafts/generated_drafts.jsonl"]):
        raise ValueError("Review sample or drafts changed since the risk plan was created")

    selected_ids = manifest["unmatched_historical_review_ids"]
    if len(selected_ids) != len(set(selected_ids)):
        raise ValueError("Risk plan contains duplicate historical review IDs")
    selected = {}
    for _, _, item in historical:
        review_id = item.get("review_id")
        if review_id not in selected_ids:
            continue
        if review_id in selected or item.get("source_file") != "generated_drafts.jsonl":
            raise ValueError(f"Invalid or duplicate historical review: {review_id}")
        record = item.get("record")
        if not isinstance(record, dict) or record.get("split") not in {"train", "validation"}:
            raise ValueError(f"Historical review is not a train/validation draft: {review_id}")
        selected[review_id] = item
    if set(selected) != set(selected_ids):
        raise ValueError("Historical reviews are missing from the source sample")

    provenance = {
        manifest_path.relative_to(root).as_posix(): _digest(manifest_bytes),
        historical_path.relative_to(root).as_posix(): _digest(historical_bytes),
        drafts_path.relative_to(root).as_posix(): _digest(draft_bytes),
    }
    snapshots = {}
    for path in snapshot_paths:
        data, rows = _read_jsonl(path)
        _check_splits(rows, path.name)
        provenance[path.relative_to(root).as_posix()] = _digest(data)
        snapshots[path.name] = _index(rows)

    current_index = _index(drafts)
    results = []
    for review_id in selected_ids:
        item = selected[review_id]
        record = item["record"]
        status, candidates = match_record(record, current_index)
        evidence = {}
        for name, index in snapshots.items():
            snapshot_status, snapshot_candidates = match_record(record, index)
            evidence[name] = {
                "status": snapshot_status,
                "candidates": snapshot_candidates,
            }
        results.append({
            "review_id": review_id,
            "historical_status": item["review"]["status"],
            "historical_record_sha256": _record_hash(record),
            "historical_stratum": {
                key: record.get(key) for key in ("intent", "language", "split", "comparison_type")
            },
            "status": status,
            "reason": {
                "matched_identical": "A unique full-record match exists in the current drafts.",
                "nonidentical_candidate": "A unique ID or exact-text candidate exists, but the full record differs.",
                "ambiguous": "Multiple candidate records prevent a unique match.",
                "unmatched": "No full-record, stable-ID, or exact-text match exists in the current drafts.",
            }[status],
            "current_candidates": candidates,
            "snapshot_evidence": evidence,
            "decision_transferred": False,
        })

    counts = Counter(item["status"] for item in results)
    report = {
        "version": 1,
        "scope": "Previously unmatched historical human reviews versus current train/validation drafts",
        "matching_policy": (
            "Full-record identity first; otherwise record id and exact text are candidate "
            "evidence only. Numeric and line-derived IDs are ignored. Source line numbers "
            "locate records, never establish identity. "
            "No human decisions are transferred."
        ),
        "source_sha256": provenance,
        "counts": {name: counts[name] for name in (
            "matched_identical", "nonidentical_candidate", "unmatched", "ambiguous"
        )},
        "total": len(results),
        "results": results,
    }
    for relative, digest in provenance.items():
        if _digest((root / Path(relative)).read_bytes()) != digest:
            raise RuntimeError(f"Input changed during reconciliation: {relative}")
    with output.open("x", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-name", default="historical_reconciliation_20261219.json")
    args = parser.parse_args()
    report = reconcile(output_name=args.output_name)
    print(json.dumps({"total": report["total"], "counts": report["counts"]}, indent=2))


if __name__ == "__main__":
    main()
