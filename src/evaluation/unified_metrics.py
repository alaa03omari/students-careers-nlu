"""Shared intent and normalized slot-pair scoring for experimental evaluation."""

from collections import Counter

from src.data.normalization import normalize_text
from src.evaluation.compare_intents import metrics as intent_metrics


def slot_pairs(slots):
    return Counter((slot["name"], normalize_text(slot["value"])) for slot in slots)


def _slot_differences(row):
    gold = slot_pairs(row["gold"]["slots"])
    predicted = slot_pairs(row["prediction"]["slots"]) if row["status"] == "success" else Counter()
    return gold, predicted


def _serialize_pairs(pairs):
    return [
        {"name": name, "value": value, "count": count}
        for (name, value), count in sorted(pairs.items())
    ]


def score_system(rows, slots_supported):
    if not rows:
        raise ValueError("Cannot score empty predictions")
    for row in rows:
        if row["status"] == "success":
            if row["prediction"] is None or row["error"] is not None:
                raise ValueError("Successful prediction is missing or has an error")
            slots = row["prediction"]["slots"]
            if (slots_supported and not isinstance(slots, list)) or (not slots_supported and slots is not None):
                raise ValueError("Prediction slot availability differs from system support")
        elif row["status"] != "failure" or row["prediction"] is not None or row["error"] is None:
            raise ValueError("Invalid failed prediction")
    intent_rows = [
        {
            "gold": row["gold"]["intent"],
            "prediction": row["prediction"]["intent"] if row["status"] == "success" else None,
            "latency_ms": row["latency_ms"],
        }
        for row in rows
    ]
    result = intent_metrics(intent_rows)
    oos_rows = [row for row in intent_rows if row["gold"] == "out_of_scope"]
    result["out_of_scope_recall"] = (
        sum(row["prediction"] == "out_of_scope" for row in oos_rows) / len(oos_rows)
        if oos_rows else None
    )
    result["unsupported_reasons"] = {}
    if not oos_rows:
        result["unsupported_reasons"]["out_of_scope_recall"] = "No out-of-scope gold records."
    result["malformed_output_count"] = sum(
        row["error"] is not None and row["error"]["kind"] == "malformed_output" for row in rows
    )
    result["api_failure_count"] = sum(
        row["error"] is not None and row["error"]["kind"] == "api_failure" for row in rows
    )
    if rows[0]["system"] == "arabert":
        result["malformed_output_count"] = None
        result["api_failure_count"] = None
        result["unsupported_reasons"].update({
            "malformed_output_count": "AraBERT does not produce LLM JSON output.",
            "api_failure_count": "AraBERT inference does not call an API.",
        })
    if not slots_supported:
        result["slot_f1"] = None
        result["slot_counts"] = None
        result["full_message_accuracy"] = None
        reason = "This system does not predict slots."
        result["unsupported_reasons"].update({"slot_f1": reason, "full_message_accuracy": reason})
        return result
    tp = fp = fn = full_correct = 0
    for row in rows:
        gold, predicted = _slot_differences(row)
        tp += sum((gold & predicted).values())
        fp += sum((predicted - gold).values())
        fn += sum((gold - predicted).values())
        if (
            row["status"] == "success" and row["prediction"]["intent"] == row["gold"]["intent"]
            and predicted == gold
        ):
            full_correct += 1
    denominator = 2 * tp + fp + fn
    result["slot_counts"] = {"true_positives": tp, "false_positives": fp, "false_negatives": fn}
    result["slot_f1"] = 2 * tp / denominator if denominator else None
    if not denominator:
        result["unsupported_reasons"]["slot_f1"] = "No gold or predicted slot pairs."
    result["full_message_accuracy"] = full_correct / len(rows)
    return result


def error_analysis(rows, slots_supported):
    errors = []
    for row in rows:
        reasons = []
        if row["status"] != "success":
            reasons.append("prediction_failed")
        elif row["prediction"]["intent"] != row["gold"]["intent"]:
            reasons.append("intent_mismatch")
        missing, extra = None, None
        if slots_supported:
            gold, predicted = _slot_differences(row)
            missing = _serialize_pairs(gold - predicted)
            extra = _serialize_pairs(predicted - gold)
            if row["status"] == "success" and (missing or extra):
                reasons.append("slot_mismatch")
        if reasons:
            errors.append({
                "metrics_scope": row["metrics_scope"], "system": row["system"],
                "id": row["id"], "language": row["language"],
                "reasons": reasons, "gold_intent": row["gold"]["intent"],
                "predicted_intent": row["prediction"]["intent"] if row["status"] == "success" else None,
                "missing_slots": missing, "extra_slots": extra, "error": row["error"],
            })
    return errors


def validate_paired_rows(records, results):
    expected = [record.id for record in records]
    if len(set(expected)) != len(expected):
        raise ValueError("Duplicate validation record IDs")
    for system, rows in results.items():
        if [row["id"] for row in rows] != expected or any(row["system"] != system for row in rows):
            raise ValueError("Systems must use the same validation records in the same order")
        if any(row["gold"]["intent"] != record.intent.value for row, record in zip(rows, records)):
            raise ValueError("Predictions do not match validation gold labels")
        for row, record in zip(rows, records):
            gold = Counter((slot.name.value, normalize_text(slot.value)) for slot in record.slots)
            if slot_pairs(row["gold"]["slots"]) != gold:
                raise ValueError("Predictions do not match validation gold slots")
