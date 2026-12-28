"""Offline blind review. No automatic acceptance or training export."""
import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from src.data.careers import coordination
from src.data.careers.build import DEV, TARGET, digest, encode, path_for, validate

STEPS = ("review_1","review_2","adjudicated","approved")
IMMUTABLE = ("id","text","split","normalized_text","normalization_version","schema_version")
REVIEW_DIMENSIONS = (
    "segments",
    "intent",
    "no_task_vs_out_of_scope",
    "dialogue_act",
    "slots",
    "slot_ownership",
    "comparisons",
    "emotion",
    "emotion_evidence",
    "language",
    "dialect",
    "script_style",
    "orthography",
    "offsets",
)
_AI_REVIEWER_TOKENS = frozenset({
    "ai", "llm", "bot", "auto", "automated", "qwen", "arabert", "ollama",
    "gpt", "claude", "gemini", "model", "machine", "synthetic", "codex",
})


def _is_ai_reviewer(reviewer: str) -> bool:
    tokens = [tok for tok in re.split(r"[^a-z\u0600-\u06ff]+", reviewer.strip().casefold()) if tok]
    return any(tok in _AI_REVIEWER_TOKENS for tok in tokens)


def _validate_issues(event) -> list[dict]:
    """Normalize and validate optional unresolved_issues entries without dropping records."""
    raw = event.get("unresolved_issues")
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("unresolved_issues must be a list")
    normalized = []
    for item in raw:
        if isinstance(item, str):
            text = item.strip()
            if not text:
                raise ValueError("Unresolved issue description must not be blank")
            normalized.append({"task": "general", "description": text, "status": "open"})
        elif isinstance(item, dict):
            task = str(item.get("task", "")).strip()
            desc = str(item.get("description", "")).strip()
            status = item.get("status", "open")
            if not task or not desc or status not in ("open", "resolved"):
                raise ValueError("Invalid unresolved issue entry")
            normalized.append({"task": task, "description": desc, "status": status})
        else:
            raise ValueError("Invalid unresolved issue entry")
    return normalized


def _validate_issue_tags(event) -> list[str]:
    raw = event.get("issue_tags")
    if raw is None:
        return []
    if not isinstance(raw, list) or not all(isinstance(t, str) and t.strip() for t in raw):
        raise ValueError("issue_tags must be a list of non-empty strings")
    return sorted({t.strip() for t in raw})


def open_unresolved_issues(event) -> list[dict]:
    return [item for item in _validate_issues(event) if item["status"] == "open"]


def _slot_key(slot):
    return (slot["name"], slot["value"], slot["start"], slot["end"])


def _segment_spans_by_id(record):
    return {s["segment_id"]: (s["start"], s["end"]) for s in record["segments"]}


def _slots_by_id(record):
    return {s["slot_id"]: s for s in record["slots"]}


def _canonical_comparisons(record):
    segs = _segment_spans_by_id(record)
    slots = _slots_by_id(record)
    out = []
    for cmp_item in record.get("comparisons", []):
        seg_span = segs.get(cmp_item["segment_id"])
        participants = tuple(sorted(
            (
                p["entity_type"],
                p["entity_value"],
                (slots[p["slot_id"]]["start"], slots[p["slot_id"]]["end"]) if p["slot_id"] in slots else None,
            )
            for p in cmp_item["participants"]
        ))
        out.append((seg_span, cmp_item["operation"], participants))
    return sorted(out)


def compare_annotations(event_a, event_b) -> list[str]:
    """Compare two validated annotation payloads across every approved V2 review dimension."""
    ra, rb = event_a["record"], event_b["record"]
    diffs = []

    segs_a = sorted((s["start"], s["end"]) for s in ra["segments"])
    segs_b = sorted((s["start"], s["end"]) for s in rb["segments"])
    if segs_a != segs_b:
        diffs.append("segments")

    intents_a = sorted((s["start"], s["end"], s["intent"]) for s in ra["segments"])
    intents_b = sorted((s["start"], s["end"], s["intent"]) for s in rb["segments"])
    if intents_a != intents_b:
        diffs.append("intent")

    # Explicitly flag no_task vs out_of_scope confusion on overlapping or matching segments.
    boundary_set = {"no_task", "out_of_scope"}
    no_task_oos_conflict = False
    for sa in ra["segments"]:
        for sb in rb["segments"]:
            overlaps = max(sa["start"], sb["start"]) < min(sa["end"], sb["end"])
            if overlaps and {sa["intent"], sb["intent"]} == boundary_set:
                no_task_oos_conflict = True
                break
        if no_task_oos_conflict:
            break
    if no_task_oos_conflict:
        diffs.append("no_task_vs_out_of_scope")

    acts_a = sorted((s["start"], s["end"], s["dialogue_act"]) for s in ra["segments"])
    acts_b = sorted((s["start"], s["end"], s["dialogue_act"]) for s in rb["segments"])
    if acts_a != acts_b:
        diffs.append("dialogue_act")

    slots_a = sorted(_slot_key(s) for s in ra["slots"])
    slots_b = sorted(_slot_key(s) for s in rb["slots"])
    if slots_a != slots_b:
        diffs.append("slots")

    # Ownership compared by owner segment span (not arbitrary segment_id naming).
    seg_map_a, seg_map_b = _segment_spans_by_id(ra), _segment_spans_by_id(rb)
    own_a = {_slot_key(s): seg_map_a.get(s["segment_id"]) if s["segment_id"] is not None else None for s in ra["slots"]}
    own_b = {_slot_key(s): seg_map_b.get(s["segment_id"]) if s["segment_id"] is not None else None for s in rb["slots"]}
    if any(own_a[k] != own_b[k] for k in own_a.keys() & own_b.keys()):
        diffs.append("slot_ownership")

    if _canonical_comparisons(ra) != _canonical_comparisons(rb):
        diffs.append("comparisons")

    if set(ra["emotion"]) != set(rb["emotion"]):
        diffs.append("emotion")

    ev_a = sorted((e["label"], e["start"], e["end"], e["quote"]) for e in event_a.get("emotion_evidence", []))
    ev_b = sorted((e["label"], e["start"], e["end"], e["quote"]) for e in event_b.get("emotion_evidence", []))
    if ev_a != ev_b:
        diffs.append("emotion_evidence")

    for field in ("language", "dialect", "script_style", "orthography"):
        if ra[field] != rb[field]:
            diffs.append(field)

    # Flag offset disagreement separately if exact same labels/values exist at different offsets.
    seg_intent_vals_a = sorted(s["intent"] for s in ra["segments"])
    seg_intent_vals_b = sorted(s["intent"] for s in rb["segments"])
    slot_vals_a = sorted((s["name"], s["value"]) for s in ra["slots"])
    slot_vals_b = sorted((s["name"], s["value"]) for s in rb["slots"])
    ev_vals_a = sorted((e["label"], e["quote"]) for e in event_a.get("emotion_evidence", []))
    ev_vals_b = sorted((e["label"], e["quote"]) for e in event_b.get("emotion_evidence", []))
    if (
        (segs_a != segs_b and seg_intent_vals_a == seg_intent_vals_b)
        or (slots_a != slots_b and slot_vals_a == slot_vals_b)
        or (ev_a != ev_b and ev_vals_a == ev_vals_b)
    ):
        diffs.append("offsets")

    return diffs


def queue_state(events, disagreements=None):
    """Classify an already checked ledger for filtering or display."""
    if len(events) == 0:
        return "pending_review"
    if len(events) == 1:
        return "in_review"
    if len(events) == 2:
        if disagreements is None:
            disagreements = compare_annotations(events[0], events[1])
        return "needs_adjudication" if disagreements else "agreed_awaiting_signoff"
    if len(events) == 3:
        return "blocked_unresolved" if open_unresolved_issues(events[2]) else "adjudicated"
    return "approved"


def status_detail(row, events) -> dict:
    """Return granular review-queue status without mutating ledger rules."""
    base_state = check(row, events)
    disagreements = compare_annotations(events[0], events[1]) if len(events) >= 2 else []
    adjudication_changes = compare_annotations(row, events[2]) if len(events) >= 3 else []
    open_issues = open_unresolved_issues(events[-1]) if events else []
    all_tags = sorted({tag for ev in events for tag in _validate_issue_tags(ev)})
    return {
        "ledger_state": base_state,
        "queue_state": queue_state(events, disagreements),
        "disagreement_tasks": disagreements,
        "adjudication_required": len(events) >= 2 and bool(disagreements),
        "changes_vs_candidate_tasks": adjudication_changes,
        "unresolved_issues": _validate_issues(events[-1]) if events else [],
        "open_issue_count": len(open_issues),
        "issue_tags": all_tags,
    }


def candidates(split):
    path = path_for(split)
    raw = path.read_text(encoding="utf8")
    expected = json.loads((DEV/"summary.json").read_text(encoding="utf8"))["sha256"][split]
    if digest(raw)!=expected:
        raise ValueError("Snapshot mismatch")
    for line in raw.splitlines():
        row=json.loads(line)
        if row["record"]["split"]!=split:
            raise ValueError("Incorrect split")
        yield row


def blank(row):
    r=row["record"]
    return dict(id=r["id"],snapshot=digest(encode(row)),record={k:r[k] for k in IMMUTABLE},
                emotion_evidence=[],reviewer="",reason="",decision="")


def check(row, events):
    """Replay in order. Identifiers are local attestations, not authenticated identities."""
    original=row["record"]
    reviewers=set()
    for step,event in enumerate(events):
        if step>=len(STEPS) or event["decision"]!=STEPS[step]:
            raise ValueError("Out of sequence")
        if event["snapshot"]!=digest(encode(row)) or event["id"]!=original["id"]:
            raise ValueError("Stale review")
        reviewer=event["reviewer"].strip().casefold()
        if not reviewer or not event["reason"].strip() or (step<3 and reviewer in reviewers):
            raise ValueError("Independent reviewer and reason required")
        if _is_ai_reviewer(reviewer):
            raise ValueError("AI or automated reviewer cannot submit human review")
        reviewers.add(reviewer)
        if any(original[k]!=event["record"][k] for k in IMMUTABLE):
            raise ValueError("Original text or split changed")
        if "source" in event and event["source"] != row["provenance"]:
            raise ValueError("Provenance changed")
        if "group" in event and event["group"] != row["group"]:
            raise ValueError("Group changed")
        _validate_issues(event)
        _validate_issue_tags(event)
        validate(event)
        if step==3:
            if any(event[k]!=events[2][k] for k in ("record","emotion_evidence")):
                raise ValueError("Approval requires exact adjudicated payload")
            if open_unresolved_issues(events[2]) or open_unresolved_issues(event):
                raise ValueError("Cannot approve record with open unresolved issues")
    return ("pending_review","in_review","reviewed","adjudicated","approved")[len(events)]


def history(split,row):
    folder=path_for(split).parent/"decisions"/row["record"]["id"]
    events=[json.loads(p.read_text(encoding="utf8")) for p in sorted(folder.glob("*.json"))]
    check(row,events)
    return folder,events


def eligible(events, reviewer):
    if len(events) >= len(STEPS):
        return False
    if len(events) == 3:
        return not open_unresolved_issues(events[2])
    return all(e["reviewer"].strip().casefold() != reviewer.strip().casefold() for e in events)


def claim(split, row, reviewer, decision, token=None, *, release=False):
    if split not in ("train", "validation"):
        raise ValueError("Development records only")
    reviewer = reviewer.strip()
    if not reviewer or _is_ai_reviewer(reviewer):
        raise ValueError("Independent human reviewer required")
    with coordination.transaction(DEV) as db:
        _, events = history(split, row)
        if not eligible(events, reviewer) or STEPS[len(events)] != decision:
            raise coordination.Conflict("Stage unavailable or independent reviewer required.")
        lease = coordination.reserve(db, split, row["record"]["id"], decision, reviewer, token, release)
        return lease, events


def submit(split, event, *, claim_token=None, require_claim=False):
    row = next(x for x in candidates(split) if x["record"]["id"] == event["id"])
    root = path_for(split).parent
    with coordination.transaction(root) as db:
        folder, events = history(split, row)
        event = dict(event, recorded_at=datetime.now(timezone.utc).isoformat(),
                     source=row["provenance"], group=row["group"])
        if claim_token is not None:
            coordination.reserve(db, split, event["id"], event["decision"], event["reviewer"],
                                 claim_token, release=True)
        check(row, events + [event])
        if claim_token is None:
            if require_claim:
                raise coordination.Conflict("Claim this stage before submitting.")
            # Offline CLI can only take a free stage in this same transaction.
            coordination.reserve(db, split, event["id"], event["decision"], event["reviewer"])
            db.execute("DELETE FROM leases WHERE split=? AND id=?", (split, event["id"]))
        folder.mkdir(exist_ok=True, parents=True)
        coordination.publish(folder / f"{len(events)+1}.json", encode(event) + "\n", exclusive=True)
    return row, events + [event]


def approved_development(split):
    if split not in ("train","validation"):
        raise ValueError("Held-out data prohibited")
    records=[]
    for row in candidates(split):
        _,events=history(split,row)
        if check(row,events)!="approved":
            raise ValueError("Unapproved candidate. Development export blocked.")
        records.append(validate(events[-1]))
    if len(records)!=TARGET[split]:
        raise ValueError("Incomplete split")
    return records


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=TARGET)
    p.add_argument("--submit",type=Path)
    p.add_argument("--blind",type=Path)
    p.add_argument("--held-out-review",action="store_true")
    args=p.parse_args()
    if args.split=="test" and not args.held_out_review:
        p.error("Held-out reviewer access requires --held-out-review")
    if args.submit:
        submit(args.split,json.loads(args.submit.read_text(encoding="utf8")))
    elif args.blind:
        if args.split=="test" and args.blind.resolve().parent!=path_for("test").parent:
            p.error("Keep blind test forms in the protected directory")
        with args.blind.open("x",encoding="utf8") as f:
            for item in candidates(args.split):
                f.write(encode(blank(item))+"\n")
    else:
        from collections import Counter
        print(Counter(check(r,history(args.split,r)[1]) for r in candidates(args.split)))
