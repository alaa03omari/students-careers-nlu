"""Full-dataset blind human review queue and aggregate coverage reporting.

Covers all 2,016 records across train (1,411), validation (302), and test (303).
Never writes test record texts, IDs, or labels outside data/protected-test-careers/.
Never fabricates human annotations or marks unreviewed records as approved.
"""
import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic

from src.data.careers.coordination import publish, transaction

from src.data.careers.build import DEV, ROOT, SEALED, TARGET, digest, encode, path_for
from src.data.careers.review import (
    REVIEW_DIMENSIONS,
    blank,
    candidates,
    history,
    status_detail,
)

REPORT_JSON = ROOT / "reports/careers_review/coverage_report.json"
REPORT_MD = ROOT / "docs/CAREERS_REVIEW_COVERAGE.md"

ALLOWED_BLIND_KEYS = frozenset({
    "id", "snapshot", "record", "emotion_evidence", "reviewer", "reason", "decision",
})


def blind_path(split: str) -> Path:
    if split not in TARGET:
        raise ValueError("Unknown partition")
    return (SEALED / "blind.jsonl") if split == "test" else (DEV / f"{split}.blind.jsonl")


def queue_path(split: str) -> Path:
    if split not in TARGET:
        raise ValueError("Unknown partition")
    return (SEALED / "review_queue/test.queue.jsonl") if split == "test" else (DEV / f"review_queue/{split}.queue.jsonl")


def verify_blind_form(split: str, rows: list[dict]) -> dict:
    """Ensure the blind form covers 100% of split records with zero label leakage."""
    path = blind_path(split)
    if not path.exists():
        raise FileNotFoundError(f"Missing blind form: {path}")
    lines = path.read_text(encoding="utf8").splitlines()
    if len(lines) != len(rows):
        raise ValueError(f"Blind form count mismatch for {split}: {len(lines)} != {len(rows)}")
    for idx, (line, row) in enumerate(zip(lines, rows), 1):
        form = json.loads(line)
        expected = blank(row)
        if set(form.keys()) != ALLOWED_BLIND_KEYS:
            raise ValueError(f"Blind form key leakage or missing field at {split} row {idx}")
        if form != expected:
            raise ValueError(f"Blind form mismatch at {split} row {idx}")
    return {
        "path": str(path.relative_to(ROOT)).replace("\\", "/") if path.is_relative_to(ROOT) else str(path),
        "records": len(lines),
        "verified": True,
        "sha256": digest(path.read_text(encoding="utf8")),
    }


def visible_status(row: dict, events: list[dict]) -> dict:
    """Keep reviewer-authored notes out of blind views, including aggregate keys."""
    detail = status_detail(row, events)
    if len(events) < 2:
        detail.update(unresolved_issues=[], open_issue_count=0, issue_tags=[])
    return detail


def _slot_summary(event: dict | None, *, blind: bool = False) -> dict:
    if event is None:
        return {"completed": False, "reviewer": None, "recorded_at": None, "reason": None}
    return {
        "completed": True,
        "reviewer": event["reviewer"],
        "recorded_at": event.get("recorded_at"),
        "reason": None if blind else event["reason"],
    }


def build_queue_entry(position: int, row: dict, events: list[dict], blind_ref: str) -> dict:
    """Build a blind-safe queue row containing zero candidate annotations."""
    detail = visible_status(row, events)
    record = row["record"]
    entry = {
        "queue_position": position,
        "id": record["id"],
        "split": record["split"],
        "snapshot": digest(encode(row)),
        "group": row["group"],
        "candidate_status": row["status"],
        "provenance": row["provenance"],
        "char_length": len(record["text"]),
        "blind_form": blind_ref,
        "required_dimensions": list(REVIEW_DIMENSIONS),
        "review_state": detail["queue_state"],
        "ledger_state": detail["ledger_state"],
        "review_1": _slot_summary(events[0] if events else None, blind=len(events) < 2),
        "review_2": _slot_summary(events[1] if len(events) >= 2 else None),
        "adjudicated": _slot_summary(events[2] if len(events) >= 3 else None),
        "approved": _slot_summary(events[3] if len(events) >= 4 else None),
        "adjudication_required": detail["adjudication_required"],
        "disagreement_tasks": detail["disagreement_tasks"],
        "unresolved_issues": detail["unresolved_issues"],
        "open_issue_count": detail["open_issue_count"],
        "issue_tags": detail["issue_tags"],
    }
    # Only attach diff summary vs candidate after third-reviewer adjudication (never before).
    if len(events) >= 3:
        entry["changes_vs_candidate_tasks"] = detail["changes_vs_candidate_tasks"]
    return entry


def _summarize_split(split: str, rows: list[dict], events_by_id: dict[str, list[dict]], blind_info: dict) -> dict:
    state_counts = Counter()
    reviewer_counts = Counter()
    disagreements_by_task = Counter()
    candidate_changes_by_task = Counter()
    unresolved_by_task = Counter()
    issue_tags_by_task = Counter()
    source_counts = Counter()
    status_counts = Counter()
    review_1_done = 0
    two_reviews_done = 0
    adjudicated_or_approved = 0
    approved_count = 0
    disagreement_messages = 0

    for row in rows:
        events = events_by_id[row["record"]["id"]]
        detail = visible_status(row, events)
        state_counts[detail["queue_state"]] += 1
        source_counts[row["provenance"]["source"]] += 1
        status_counts[row["status"]] += 1
        for ev in events:
            reviewer_counts[ev["reviewer"].strip()] += 1
        if len(events) >= 1:
            review_1_done += 1
        if len(events) >= 2:
            two_reviews_done += 1
            if detail["disagreement_tasks"]:
                disagreement_messages += 1
                disagreements_by_task.update(detail["disagreement_tasks"])
        if len(events) >= 3:
            adjudicated_or_approved += 1
            candidate_changes_by_task.update(detail["changes_vs_candidate_tasks"])
        if len(events) >= 4:
            approved_count += 1
        for issue in detail["unresolved_issues"]:
            if issue["status"] == "open":
                unresolved_by_task[issue["task"]] += 1
        issue_tags_by_task.update(detail["issue_tags"])

    return {
        "total": len(rows),
        "target": TARGET[split],
        "matches_target": len(rows) == TARGET[split],
        "reviewed_any": review_1_done,
        "review_1_completed": review_1_done,
        "two_reviews_completed": two_reviews_done,
        "unreviewed": state_counts["pending_review"],
        "in_review": state_counts["in_review"],
        "disagreement_messages": disagreement_messages,
        "needs_adjudication": state_counts["needs_adjudication"],
        "agreed_awaiting_signoff": state_counts["agreed_awaiting_signoff"],
        "blocked_unresolved": state_counts["blocked_unresolved"],
        "adjudicated_awaiting_approval": state_counts["adjudicated"],
        "adjudicated_total": adjudicated_or_approved,
        "approved_gold": approved_count,
        "queue_states": {
            key: state_counts[key]
            for key in (
                "pending_review", "in_review", "needs_adjudication",
                "agreed_awaiting_signoff", "blocked_unresolved", "adjudicated", "approved",
            )
        },
        "candidate_status": dict(sorted(status_counts.items())),
        "sources": dict(sorted(source_counts.items())),
        "unique_reviewers": len(reviewer_counts),
        "disagreements_by_task": {task: disagreements_by_task[task] for task in REVIEW_DIMENSIONS},
        "candidate_changes_by_task": {task: candidate_changes_by_task[task] for task in REVIEW_DIMENSIONS},
        "open_unresolved_by_task": dict(sorted(unresolved_by_task.items())),
        "issue_tags_by_task": dict(sorted(issue_tags_by_task.items())),
        "blind_form": blind_info,
    }


def _check_gitignore_test_isolation() -> bool:
    gi = ROOT / ".gitignore"
    if not gi.exists():
        return False
    text = gi.read_text(encoding="utf8")
    return "protected-test*" in text or "protected-test-careers" in text


_last_refresh = {}


def sync_queues_and_report(*, held_out_review=False, write=True, splits=None, after_submit=False):
    if not write:
        return _build_report(held_out_review=held_out_review, write=False, splits=splits)
    requested = monotonic()
    # Serialize CLI and API writers separately from leases. Concurrent submits can
    # share a complete scan only if it started after their event was published.
    with transaction(DEV, "reports"):
        if after_submit and not held_out_review and splits is None:
            if _last_refresh.get(DEV, -1) >= requested and REPORT_JSON.exists():
                return json.loads(REPORT_JSON.read_text(encoding="utf8"))
        started = monotonic()
        _last_refresh.pop(DEV, None)
        result = _build_report(held_out_review=held_out_review, write=True, splits=splits)
        if splits is None:
            _last_refresh[DEV] = started
        return result


def _build_report(
    *,
    held_out_review: bool = False,
    write: bool = True,
    splits: tuple[str, ...] | None = None,
) -> dict:
    """Build queues for requested splits and an aggregate-only coverage report.

    Accessing `test` requires `held_out_review=True` and writes its queue ONLY
    inside `data/protected-test-careers/review_queue/`.
    """
    selected = tuple(splits) if splits is not None else (tuple(TARGET) if held_out_review else ("train", "validation"))
    if "test" in selected and not held_out_review:
        raise ValueError("Held-out test queue access requires held_out_review=True")

    seen_ids: dict[str, str] = {}
    per_split: dict[str, dict] = {}
    summary = json.loads((DEV / "summary.json").read_text(encoding="utf8"))

    for split in selected:
        rows = list(candidates(split))
        if len(rows) != TARGET[split]:
            raise ValueError(f"Split {split} count {len(rows)} does not match target {TARGET[split]}")
        for row in rows:
            rid = row["record"]["id"]
            if rid in seen_ids:
                raise ValueError(f"Duplicate or cross-split ID detected: {rid}")
            seen_ids[rid] = split
        blind_info = verify_blind_form(split, rows)
        events_by_id = {row["record"]["id"]: history(split, row)[1] for row in rows}
        if write:
            qpath = queue_path(split)
            if split == "test" and not qpath.resolve().is_relative_to(SEALED.resolve()):
                raise ValueError("Test queue must stay inside protected directory")
            qpath.parent.mkdir(parents=True, exist_ok=True)
            payload = "".join(
                encode(build_queue_entry(i, row, events_by_id[row["record"]["id"]], blind_info["path"])) + "\n"
                for i, row in enumerate(rows, 1)
            )
            publish(qpath, payload)
        split_summary = _summarize_split(split, rows, events_by_id, blind_info)
        qpath = queue_path(split)
        split_summary["queue_file"] = (
            str(qpath.relative_to(ROOT)).replace("\\", "/") if qpath.is_relative_to(ROOT) else str(qpath)
        )
        split_summary["queue_sha256"] = digest(qpath.read_text(encoding="utf8")) if qpath.exists() else None
        split_summary["snapshot_sha256"] = summary["sha256"][split]
        per_split[split] = split_summary

    totals = {
        "target_messages": sum(TARGET[s] for s in selected),
        "total": sum(per_split[s]["total"] for s in selected),
        "review_1_completed": sum(per_split[s]["review_1_completed"] for s in selected),
        "two_reviews_completed": sum(per_split[s]["two_reviews_completed"] for s in selected),
        "unreviewed": sum(per_split[s]["unreviewed"] for s in selected),
        "in_review": sum(per_split[s]["in_review"] for s in selected),
        "disagreement_messages": sum(per_split[s]["disagreement_messages"] for s in selected),
        "needs_adjudication": sum(per_split[s]["needs_adjudication"] for s in selected),
        "agreed_awaiting_signoff": sum(per_split[s]["agreed_awaiting_signoff"] for s in selected),
        "blocked_unresolved": sum(per_split[s]["blocked_unresolved"] for s in selected),
        "adjudicated_awaiting_approval": sum(per_split[s]["adjudicated_awaiting_approval"] for s in selected),
        "adjudicated_total": sum(per_split[s]["adjudicated_total"] for s in selected),
        "approved_gold": sum(per_split[s]["approved_gold"] for s in selected),
    }

    disagreements_by_task = {
        task: sum(per_split[s]["disagreements_by_task"][task] for s in selected)
        for task in REVIEW_DIMENSIONS
    }
    candidate_changes_by_task = {
        task: sum(per_split[s]["candidate_changes_by_task"][task] for s in selected)
        for task in REVIEW_DIMENSIONS
    }
    open_unresolved_by_task: Counter = Counter()
    issue_tags_by_task: Counter = Counter()
    for s in selected:
        open_unresolved_by_task.update(per_split[s]["open_unresolved_by_task"])
        issue_tags_by_task.update(per_split[s]["issue_tags_by_task"])

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "pending_human_review" if totals["approved_gold"] < totals["total"] else "approved",
        "human_review_policy": {
            "ai_annotations_accepted_as_gold": False,
            "independent_human_reviews_required": 2,
            "third_reviewer_adjudication_required_for_disagreement": True,
            "four_step_ledger": ["review_1", "review_2", "adjudicated", "approved"],
            "original_text_and_offsets_immutable": True,
            "delete_difficult_records": False,
            "cross_split_moves_allowed": False,
            "test_used_for_tuning": False,
        },
        "test_isolation": {
            "test_included_in_aggregates": "test" in selected,
            "test_queue_location": "data/protected-test-careers/review_queue/test.queue.jsonl",
            "test_blind_form_location": "data/protected-test-careers/blind.jsonl",
            "test_contents_or_ids_in_report": False,
            "gitignore_excludes_protected_test": _check_gitignore_test_isolation(),
            "approved_development_blocks_test": True,
        },
        "review_dimensions": list(REVIEW_DIMENSIONS),
        "totals": totals,
        "splits": per_split,
        "recurring_issues": {
            "disagreements_by_task": disagreements_by_task,
            "adjudicated_changes_vs_candidate_by_task": candidate_changes_by_task,
            "open_unresolved_by_task": dict(sorted(open_unresolved_by_task.items())),
            "issue_tags_by_task": dict(sorted(issue_tags_by_task.items())),
        },
        "unapproved_candidate_snapshot_reference": {
            "warning": "PROPOSED CANDIDATE LABELS ONLY — NOT HUMAN REVIEWED AND NOT GOLD",
            "counts": summary["counts"],
            "splits": summary["splits"],
            "groups": summary["groups"],
            "shared_groups": summary["shared_groups"],
            "shared_segment_templates": summary["shared_segment_templates"],
            "duplicates": summary["duplicates"],
            "near_duplicates": summary["near_duplicates"],
            "no_task_segments": summary["distribution"]["intent"].get("no_task", 0),
            "out_of_scope_segments": summary["distribution"]["intent"].get("out_of_scope", 0),
            "slot_counts": summary["distribution"]["slot"],
            "language_counts": summary["distribution"]["language"],
            "dialect_counts": summary["distribution"]["dialect"],
            "script_style_counts": summary["distribution"]["script_style"],
            "orthography_counts": summary["distribution"]["orthography"],
            "emotion_counts": summary["distribution"]["emotion"],
            "source_counts": summary["distribution"]["source"],
        },
    }

    if write:
        # Preserve the previously published protected aggregate without opening
        # the held-out split. API responses still pass through _protected_counts.
        if selected == ("train", "validation") and REPORT_JSON.exists():
            previous = json.loads(REPORT_JSON.read_text(encoding="utf8"))
            protected = previous.get("splits", {}).get("test")
            if (protected and previous.get("test_isolation", {}).get("test_contents_or_ids_in_report") is False):
                per_split["test"] = protected
                for key in totals:
                    totals[key] += protected.get(key, 0)
                totals["target_messages"] = sum(TARGET.values())
                report["test_isolation"]["test_included_in_aggregates"] = True
                report["status"] = "pending_human_review" if totals["approved_gold"] < totals["total"] else "approved"
        REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
        REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
        publish(REPORT_MD, render_markdown(report))
        publish(REPORT_JSON, json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


def render_markdown(report: dict) -> str:
    t = report["totals"]
    lines = [
        "# تقرير تغطية المراجعة البشرية وجودة البيانات (Students & Careers NLU)",
        "",
        f"- **تاريخ التوليد (UTC):** `{report['generated_at']}`",
        f"- **الحالة العامة:** `{report['status']}`",
        f"- **تنبيه:** لا توجد موافقات أو تسميات بشرية وهمية. المراجعات البشرية الفعلية المعتمدة حاليًا: **{t['approved_gold']} / {t['total']}**.",
        "",
        "## 1. ملخص التغطية الكلي",
        "",
        "| المؤشر | العدد |",
        "|---|---:|",
        f"| إجمالي السجلات | {t['total']} |",
        f"| غير مراجع (`pending_review`) | {t['unreviewed']} |",
        f"| مراجعة واحدة مكتملة (`in_review`) | {t['in_review']} |",
        f"| مراجعتان مكتملتان | {t['two_reviews_completed']} |",
        f"| حالات اختلاف بين المراجعين (`needs_adjudication`) | {t['disagreement_messages']} |",
        f"| متفق عليها بانتظار التوقيع النهائي (`agreed_awaiting_signoff`) | {t['agreed_awaiting_signoff']} |",
        f"| موقوفة بمشكلات مفتوحة (`blocked_unresolved`) | {t['blocked_unresolved']} |",
        f"| محكّمة بانتظار الاعتماد (`adjudicated`) | {t['adjudicated_awaiting_approval']} |",
        f"| معتمدة Gold (`approved`) | {t['approved_gold']} |",
        "",
        "## 2. التوزيع حسب التقسيم (Train / Validation / Test)",
        "",
        "| التقسيم | الإجمالي | غير مراجع | قيد المراجعة | اختلاف | محكّم | موقوف | معتمد Gold | حالة نموذج الإخفاء | ملف الصف |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for split, s in report["splits"].items():
        blind_ok = "متحقق" if s["blind_form"]["verified"] else "غير متحقق"
        lines.append(
            f"| `{split}` | {s['total']} | {s['unreviewed']} | {s['in_review']} | "
            f"{s['disagreement_messages']} | {s['adjudicated_total']} | {s['blocked_unresolved']} | "
            f"{s['approved_gold']} | {blind_ok} ({s['blind_form']['records']}) | `{s['queue_file']}` |"
        )
    lines.extend([
        "",
        "## 3. الأخطاء والاختلافات المتكررة حسب كل Annotation Task",
        "",
        "| المهمة (Task) | اختلافات المراجعين | تعديلات التحكيم عن المقترح | مشكلات مفتوحة |",
        "|---|---:|---:|---:|",
    ])
    rec = report["recurring_issues"]
    for task in report["review_dimensions"]:
        lines.append(
            f"| `{task}` | {rec['disagreements_by_task'][task]} | "
            f"{rec['adjudicated_changes_vs_candidate_by_task'][task]} | "
            f"{rec['open_unresolved_by_task'].get(task, 0)} |"
        )
    lines.extend([
        "",
        "## 4. عزل Test وضوابط الحماية",
        "",
        f"- **ملف صف Test المحمي:** `{report['test_isolation']['test_queue_location']}` (لا يُنشأ ولا يُقرأ إلا بتفعيل `--held-out-review`).",
        f"- **نموذج الإخفاء الأعمى لـTest:** `{report['test_isolation']['test_blind_form_location']}`.",
        f"- **استثناء مجلد الاختبار في `.gitignore`:** `{report['test_isolation']['gitignore_excludes_protected_test']}`.",
        f"- **منع تضمين نصوص أو معرّفات Test في التقرير:** `{not report['test_isolation']['test_contents_or_ids_in_report']}`.",
        f"- **حجب `approved_development('test')`:** `{report['test_isolation']['approved_development_blocks_test']}`.",
        "",
        "## 5. مرجع لقطة المرشحات الأولية (غير معتمدة — ليست Gold)",
        "",
        "> **تحذير:** الأرقام التالية تخص الوسوم المقترحة آليًا/محليًا في لقطة البناء فقط لإرشاد تخطيط المراجعة البشرية، ولا تمثّل تسميات Gold أو نتائج مراجعة بشرية.",
        "",
    ])
    ref = report["unapproved_candidate_snapshot_reference"]
    lines.extend([
        f"- عدد الرسائل المرشحة: **{ref['counts']['messages']}** (مولّدة داخليًا: {ref['counts']['generated_candidate']}، مستوردة من `AmazonScience/massive`: {ref['counts']['imported_candidate']}).",
        f"- مقاطع `no_task`: **{ref['no_task_segments']}** | مقاطع `out_of_scope`: **{ref['out_of_scope_segments']}**.",
        f"- رسائل متعددة المقاطع: **{ref['counts']['multi_segment']}** | متعددة الطلبات: **{ref['counts']['multi_request']}** | بنوايا متكررة: **{ref['counts']['repeated_intent']}** | متعددة المشاعر: **{ref['counts']['multi_emotion']}** | بطول ≥120 حرفًا: **{ref['counts']['long_120']}**.",
        f"- تكرار أو تداخل عائلات بين التقسيمات: `shared_groups={ref['shared_groups']}`، `shared_segment_templates={ref['shared_segment_templates']}`، `duplicates={ref['duplicates']}`، `near_duplicates={ref['near_duplicates']}`.",
        "",
        "### آلية منع الاعتماد المبكر",
        "1. يرفض `src/data/careers/review.py` أي اعتماد قبل اكتمال 4 مراحل متتابعة: `review_1` → `review_2` → `adjudicated` → `approved`.",
        "2. يشترط معرّفات مراجعين بشر مختلفين بين المراجعة الأولى والثانية والتحكيم، ويرفض أسماء المراجعين الآليين/AI.",
        "3. يرفض تعديل `id` أو `text` أو `split` أو `normalized_text` أو `provenance` أو `group` أو تطابق غير كامل مع حمولة التحكيم.",
        "4. يرفض اعتماد أي سجل يحتوي `unresolved_issues` مفتوحة (`status='open'`)، مع حفظ السجل دون حذفه.",
        "5. ينشر كل قرار مكتملًا في ملف جديد دون استبدال أي قرار سابق.",
        "",
        "### أوامر التشغيل",
        "```powershell",
        "# تحديث صفوف التطوير والتقرير (دون الوصول إلى Test)",
        ".\\.venv\\Scripts\\python.exe -B -m src.data.careers.queue",
        "",
        "# لأمين البيانات فقط: تحديث جميع الصفوف شاملة صف Test المحمي",
        ".\\.venv\\Scripts\\python.exe -B -m src.data.careers.queue --held-out-review",
        "",
        "# تقديم مراجعة بشرية (مثال لـTrain)",
        ".\\.venv\\Scripts\\python.exe -B -m src.data.careers.review train --submit path\\to\\decision.json",
        "",
        "# تقديم مراجعة لـTest المحمي (للمراجع المخوّل فقط)",
        ".\\.venv\\Scripts\\python.exe -B -m src.data.careers.review test --held-out-review --submit path\\to\\decision.json",
        "```",
        "",
    ])
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--held-out-review", action="store_true", help="Include protected test queue and aggregates")
    parser.add_argument("--check-only", action="store_true", help="Verify without writing queue or report files")
    args = parser.parse_args(argv)
    report = sync_queues_and_report(held_out_review=args.held_out_review, write=not args.check_only)
    print(json.dumps({
        "status": report["status"],
        "totals": report["totals"],
        "test_included": report["test_isolation"]["test_included_in_aggregates"],
        "gitignore_excludes_protected_test": report["test_isolation"]["gitignore_excludes_protected_test"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
