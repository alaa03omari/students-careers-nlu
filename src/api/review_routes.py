"""Human Annotation Review API backed strictly by src.data.careers.review and queue.

No alternative approval path exists. Every submission passes through review.submit()
and review.check(). Protected test access is blocked unless both ALLOW_HELD_OUT_REVIEW=1
is set in the server environment and the request explicitly sets held_out_review=true.
"""
import json
import logging
import os
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.data.careers import coordination, review
from src.data.careers.build import TARGET, digest, encode
from src.data.careers.queue import (
    REPORT_JSON,
    REPORT_MD,
    _summarize_split,
    build_queue_entry,
    sync_queues_and_report,
    verify_blind_form,
    visible_status,
)
from src.data.careers.review import (
    IMMUTABLE,
    REVIEW_DIMENSIONS,
    STEPS,
    candidates,
    history,
    submit as ledger_submit,
)
from src.data.taxonomy import (
    ComparisonEntityType,
    ComparisonOperation,
    DialogueActType,
    DialectType,
    EmotionType,
    IntentTypeV2,
    LanguageTypeV2,
    OrthographyType,
    ScriptStyleType,
    SlotTypeV2,
)

router = APIRouter(prefix="/review", tags=["human-review"])

QUEUE_STATES = frozenset({
    "pending_review",
    "in_review",
    "needs_adjudication",
    "agreed_awaiting_signoff",
    "blocked_unresolved",
    "adjudicated",
    "approved",
})


class _StrictBody(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EmotionEvidenceItem(_StrictBody):
    label: str = Field(min_length=1)
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    quote: str = Field(min_length=1)


class UnresolvedIssueItem(_StrictBody):
    task: str = Field(min_length=1)
    description: str = Field(min_length=1)
    status: Literal["open", "resolved"] = "open"


class Reviewer(_StrictBody):
    reviewer: str = Field(min_length=1)


class Claim(Reviewer):
    decision: Literal["review_1", "review_2", "adjudicated", "approved"]
    claim_token: str | None = Field(default=None, min_length=1)


class ReviewSubmission(_StrictBody):
    claim_token: str | None = Field(default=None, min_length=1)
    snapshot: str = Field(min_length=1)
    decision: Literal["review_1", "review_2", "adjudicated", "approved"]
    reviewer: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    record: dict[str, Any]
    emotion_evidence: list[EmotionEvidenceItem] = Field(default_factory=list)
    unresolved_issues: list[UnresolvedIssueItem] = Field(default_factory=list)
    issue_tags: list[str] = Field(default_factory=list)
    held_out_review: bool = False


def _held_out_env_enabled() -> bool:
    return os.environ.get("ALLOW_HELD_OUT_REVIEW") == "1"


def _authorize_split(split: str, held_out_review: bool) -> None:
    if split not in TARGET:
        raise HTTPException(status_code=404, detail="Unknown split")
    if split == "test" and (not _held_out_env_enabled() or not held_out_review):
        raise HTTPException(
            status_code=403,
            detail="Protected test split requires ALLOW_HELD_OUT_REVIEW=1 and held_out_review=true",
        )


def _find_row(split: str, record_id: str) -> tuple[int, dict, list[dict]]:
    for position, row in enumerate(candidates(split), 1):
        if row["record"]["id"] == record_id:
            return position, row, history(split, row)[1]
    raise HTTPException(status_code=404, detail="Record not found in split")


def _review_snapshot_summary(event: dict, *, blind: bool) -> dict:
    return {
        "decision": event["decision"],
        "reviewer": event["reviewer"],
        "recorded_at": event.get("recorded_at"),
        "reason": "" if blind else event["reason"],
        "unresolved_issues": [] if blind else event.get("unresolved_issues", []),
        "issue_tags": [] if blind else event.get("issue_tags", []),
    }


@router.get("/taxonomy")
def review_taxonomy():
    return {
        "steps": list(STEPS),
        "dimensions": list(REVIEW_DIMENSIONS),
        "intents": [item.value for item in IntentTypeV2],
        "dialogue_acts": [item.value for item in DialogueActType],
        "slot_types": [item.value for item in SlotTypeV2],
        "emotions": [item.value for item in EmotionType],
        "languages": [item.value for item in LanguageTypeV2],
        "dialects": [item.value for item in DialectType],
        "script_styles": [item.value for item in ScriptStyleType],
        "orthographies": [item.value for item in OrthographyType],
        "comparison_entity_types": [item.value for item in ComparisonEntityType],
        "comparison_operations": [item.value for item in ComparisonOperation],
        "held_out_enabled": _held_out_env_enabled(),
    }


def _protected_counts(summary: dict) -> dict:
    """A stored report is not a public response. Never relay free-text keys or values."""
    counters = (
        "total", "target", "reviewed_any", "review_1_completed", "two_reviews_completed",
        "unreviewed", "in_review", "disagreement_messages", "needs_adjudication",
        "agreed_awaiting_signoff", "blocked_unresolved", "adjudicated_awaiting_approval",
        "adjudicated_total", "approved_gold", "unique_reviewers",
    )

    def counts(data, keys):
        if not isinstance(data, dict):
            return {}
        return {key: data[key] for key in keys if type(data.get(key)) is int and data[key] >= 0}

    result = counts(summary, counters)
    result["matches_target"] = result.get("total") == TARGET["test"]
    result["queue_states"] = counts(summary.get("queue_states"), QUEUE_STATES)
    for key in ("disagreements_by_task", "candidate_changes_by_task", "open_unresolved_by_task"):
        result[key] = counts(summary.get(key), REVIEW_DIMENSIONS)
    return result


@router.get("/progress")
def review_progress(held_out_review: bool = Query(default=False)):
    """Return aggregate progress per split without exposing protected test records."""
    include_live_test = held_out_review and _held_out_env_enabled()
    splits_out: dict[str, dict] = {}
    disagreements_by_task = {task: 0 for task in REVIEW_DIMENSIONS}
    candidate_changes_by_task = {task: 0 for task in REVIEW_DIMENSIONS}
    open_unresolved_by_task: dict[str, int] = {}

    for split in ("train", "validation"):
        rows = list(candidates(split))
        blind_info = verify_blind_form(split, rows)
        events_by_id = {row["record"]["id"]: history(split, row)[1] for row in rows}
        summary = _summarize_split(split, rows, events_by_id, blind_info)
        summary["protected"] = False
        splits_out[split] = summary

    if include_live_test:
        rows = list(candidates("test"))
        blind_info = verify_blind_form("test", rows)
        events_by_id = {row["record"]["id"]: history("test", row)[1] for row in rows}
        summary = _summarize_split("test", rows, events_by_id, blind_info)
        summary["protected"] = True
        splits_out["test"] = summary
    elif REPORT_JSON.exists():
        stored = json.loads(REPORT_JSON.read_text(encoding="utf8"))
        test_agg = stored.get("splits", {}).get("test")
        if (
            isinstance(test_agg, dict)
            and stored.get("test_isolation", {}).get("test_contents_or_ids_in_report") is False
        ):
            splits_out["test"] = {**_protected_counts(test_agg), "protected": True, "source": "aggregate_report"}

    active_splits = list(splits_out.values())
    for s in active_splits:
        for task in REVIEW_DIMENSIONS:
            disagreements_by_task[task] += s.get("disagreements_by_task", {}).get(task, 0)
            candidate_changes_by_task[task] += s.get("candidate_changes_by_task", {}).get(task, 0)
        for task, count in s.get("open_unresolved_by_task", {}).items():
            open_unresolved_by_task[task] = open_unresolved_by_task.get(task, 0) + count

    totals = {
        key: sum(s.get(key, 0) for s in active_splits)
        for key in (
            "total",
            "review_1_completed",
            "two_reviews_completed",
            "unreviewed",
            "in_review",
            "disagreement_messages",
            "needs_adjudication",
            "agreed_awaiting_signoff",
            "blocked_unresolved",
            "adjudicated_awaiting_approval",
            "adjudicated_total",
            "approved_gold",
        )
    }

    return {
        "status": "pending_human_review" if totals["approved_gold"] < totals["total"] else "approved",
        "held_out_enabled": _held_out_env_enabled(),
        "test_live_included": include_live_test,
        "test_aggregate_included": "test" in splits_out,
        "totals": totals,
        "splits": splits_out,
        "recurring_issues": {
            "disagreements_by_task": disagreements_by_task,
            "adjudicated_changes_vs_candidate_by_task": candidate_changes_by_task,
            "open_unresolved_by_task": dict(sorted(open_unresolved_by_task.items())),
        },
    }


@router.get("/queue/{split}")
def review_queue_list(
    split: str,
    state: str | None = Query(default=None),
    search: str | None = Query(default=None),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=25, ge=1, le=100),
    held_out_review: bool = Query(default=False),
):
    _authorize_split(split, held_out_review)
    if state is not None and state not in QUEUE_STATES:
        raise HTTPException(status_code=422, detail="Invalid queue state filter")

    needle = (search or "").strip().casefold()
    blind_ref = (
        "data/protected-test-careers/blind.jsonl"
        if split == "test"
        else f"data/careers_candidates/{split}.blind.jsonl"
    )
    leases = coordination.active(review.DEV, split) if split != "test" else {}
    items = []
    total = 0
    for position, row in enumerate(candidates(split), 1):
        rid = row["record"]["id"]
        if needle and needle not in rid.casefold() and needle not in row["group"].casefold():
            continue
        # For an unfiltered page, only replay the histories we actually show.
        events = history(split, row)[1] if state is not None else None
        if events is not None and review.queue_state(events) != state:
            continue
        total += 1
        if not offset < total <= offset + limit:
            continue
        if events is None:
            events = history(split, row)[1]
        entry = build_queue_entry(position, row, events, blind_ref)
        entry["claimed"] = len(events) < len(STEPS) and leases.get(rid) == STEPS[len(events)]
        items.append(entry)

    return {
        "split": split,
        "total": total,
        "offset": offset,
        "limit": limit,
        "items": items,
    }


@router.get("/records/{split}/{record_id}")
def review_record_detail(
    split: str,
    record_id: str,
    held_out_review: bool = Query(default=False),
):
    """Return a blind review view preserving independent human judgment.

    - review_1 / review_2: NEVER exposes candidate labels or prior reviewer labels.
    - adjudicated: exposes review_1 and review_2 payloads + disagreement_tasks.
    - approved / completed: exposes adjudicated payload for exact sign-off/audit.
    """
    _authorize_split(split, held_out_review)
    return _detail(*_find_row(split, record_id))


def _detail(position, row, events):
    detail = visible_status(row, events)
    record = row["record"]
    next_step = STEPS[len(events)] if len(events) < len(STEPS) else None

    response: dict[str, Any] = {
        "queue_position": position,
        "id": record["id"],
        "split": record["split"],
        "snapshot": digest(encode(row)),
        "group": row["group"],
        "candidate_status": row["status"],
        "provenance": row["provenance"],
        "immutable_record": {k: record[k] for k in IMMUTABLE},
        "next_step": next_step,
        "completed_steps": [ev["decision"] for ev in events],
        "prior_reviewers": [ev["reviewer"] for ev in events[:3]],
        "blind_mode": len(events) < 2,
        "status": detail,
        "history": [_review_snapshot_summary(ev, blind=len(events) < 2) for ev in events],
        "comparison_reviews": None,
        "locked_payload": None,
    }

    if len(events) == 2:
        response["comparison_reviews"] = {
            "review_1": {
                "reviewer": events[0]["reviewer"],
                "reason": events[0]["reason"],
                "record": events[0]["record"],
                "emotion_evidence": events[0]["emotion_evidence"],
                "unresolved_issues": events[0].get("unresolved_issues", []),
                "issue_tags": events[0].get("issue_tags", []),
            },
            "review_2": {
                "reviewer": events[1]["reviewer"],
                "reason": events[1]["reason"],
                "record": events[1]["record"],
                "emotion_evidence": events[1]["emotion_evidence"],
                "unresolved_issues": events[1].get("unresolved_issues", []),
                "issue_tags": events[1].get("issue_tags", []),
            },
        }
    elif len(events) >= 3:
        response["locked_payload"] = {
            "reviewer": events[2]["reviewer"],
            "reason": events[2]["reason"],
            "record": events[2]["record"],
            "emotion_evidence": events[2]["emotion_evidence"],
            "unresolved_issues": events[2].get("unresolved_issues", []),
            "issue_tags": events[2].get("issue_tags", []),
        }
    return response


@router.post("/records/{split}/{record_id}/claim")
def claim_record(split: str, record_id: str, body: Claim):
    return _change_claim(split, record_id, body, release=False)


@router.post("/records/{split}/{record_id}/release")
def release_record(split: str, record_id: str, body: Claim):
    return _change_claim(split, record_id, body, release=True)


def _change_claim(split, record_id, body, *, release):
    _authorize_split(split, False)
    position, row, _ = _find_row(split, record_id)
    try:
        lease, events = review.claim(split, row, body.reviewer, body.decision,
                                     body.claim_token, release=release)
    except coordination.Conflict as exc:
        raise HTTPException(409, str(exc)) from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    if body.claim_token is None:
        lease["record_detail"] = _detail(position, row, events)
    return lease


@router.post("/next/{split}")
def claim_next(split: str, body: Reviewer, state: str | None = None, search: str = ""):
    """Search the whole filtered split. Never reserve a page or a batch."""
    _authorize_split(split, False)
    if state is not None and state not in QUEUE_STATES:
        raise HTTPException(422, "Invalid queue state filter")
    needle = search.strip().casefold()
    leases = coordination.active(review.DEV, split)
    for position, row in enumerate(candidates(split), 1):
        rid = row["record"]["id"]
        if needle and needle not in rid.casefold() and needle not in row["group"].casefold():
            continue
        events = history(split, row)[1]
        if not review.eligible(events, body.reviewer):
            continue
        step = STEPS[len(events)]
        if leases.get(rid) == step or (state and review.queue_state(events) != state):
            continue
        try:
            lease, events = review.claim(split, row, body.reviewer, step)
        except coordination.Conflict:
            continue  # Another worker got here first. Try the next eligible record.
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        return {**lease, "record_detail": _detail(position, row, events)}
    raise HTTPException(409, "No eligible unclaimed records match these filters.")


@router.post("/records/{split}/{record_id}/submit")
def review_record_submit(
    split: str,
    record_id: str,
    body: ReviewSubmission,
):
    """Submit a single human review step strictly via src.data.careers.review.submit()."""
    _authorize_split(split, body.held_out_review)
    if body.record.get("id") != record_id:
        raise HTTPException(status_code=422, detail="Record payload id does not match route id")
    if body.record.get("split") != split:
        raise HTTPException(status_code=422, detail="Record payload split does not match route split")

    event = {
        "id": record_id,
        "snapshot": body.snapshot,
        "decision": body.decision,
        "reviewer": body.reviewer.strip(),
        "reason": body.reason.strip(),
        "record": body.record,
        "emotion_evidence": [item.model_dump() for item in body.emotion_evidence],
        "unresolved_issues": [item.model_dump() for item in body.unresolved_issues],
        "issue_tags": body.issue_tags,
    }
    try:
        row, events = ledger_submit(split, event, claim_token=body.claim_token, require_claim=split != "test")
    except coordination.Conflict as exc:
        raise HTTPException(409, str(exc)) from None
    except StopIteration:
        raise HTTPException(status_code=404, detail="Record not found in split") from None
    except FileExistsError:
        raise HTTPException(status_code=409, detail="Review step already recorded") from None
    except (ValueError, ValidationError, KeyError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None

    # Publication is the commit point. A derived report failure must never
    # prompt a reviewer to re-submit an already recorded decision.
    refreshed = True
    try:
        sync_queues_and_report(held_out_review=split == "test", write=True, after_submit=True)
    except Exception:
        logging.getLogger(__name__).exception("Review saved, queue refresh failed")
        refreshed = False
    return {
        "ok": True,
        "reports_refreshed": refreshed,
        "id": record_id,
        "split": split,
        "recorded_step": body.decision,
        "next_step": STEPS[len(events)] if len(events) < len(STEPS) else None,
        "status": visible_status(row, events),
    }
