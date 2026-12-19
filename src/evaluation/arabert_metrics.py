"""Intent and exact BIO-entity metrics without external metric services."""

from src.models.arabert_data import INTENT_LABELS, SLOT_LABELS


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def intent_metrics(predictions, gold):
    if len(predictions) != len(gold) or not gold:
        raise ValueError("Intent predictions and nonempty gold labels must have equal lengths")
    if any(value not in range(len(INTENT_LABELS)) for value in [*predictions, *gold]):
        raise ValueError("Unsupported intent label ID")
    f1s = []
    for label in range(len(INTENT_LABELS)):
        tp = sum(p == label and g == label for p, g in zip(predictions, gold))
        fp = sum(p == label and g != label for p, g in zip(predictions, gold))
        fn = sum(p != label and g == label for p, g in zip(predictions, gold))
        f1s.append(_ratio(2 * tp, 2 * tp + fp + fn))
    return {
        "accuracy": _ratio(sum(p == g for p, g in zip(predictions, gold)), len(gold)),
        "macro_f1": sum(f1s) / len(f1s),
    }


def _entities(tags):
    entities = set()
    start = None
    active = None
    for index, tag in enumerate([*tags, "O"]):
        if tag == "O":
            prefix, name = "O", None
        else:
            prefix, name = tag.split("-", 1)
            if prefix not in {"B", "I"}:
                raise ValueError(f"Invalid BIO tag: {tag}")
        if active is not None and (prefix != "I" or name != active):
            entities.add((active, start, index))
            start, active = None, None
        if prefix == "B" or (prefix == "I" and active is None):
            start, active = index, name
    return entities


def slot_metrics(predictions, gold):
    if len(predictions) != len(gold) or not gold:
        raise ValueError("Slot predictions and nonempty gold labels must have equal lengths")
    tp = fp = fn = 0
    for predicted_row, gold_row in zip(predictions, gold):
        if len(predicted_row) != len(gold_row):
            raise ValueError("Slot prediction and gold sequence lengths differ")
        predicted_tags = []
        gold_tags = []
        for prediction, expected in zip(predicted_row, gold_row):
            if expected == -100:
                continue
            if prediction not in range(len(SLOT_LABELS)) or expected not in range(len(SLOT_LABELS)):
                raise ValueError("Unsupported slot label ID")
            predicted_tags.append(SLOT_LABELS[prediction])
            gold_tags.append(SLOT_LABELS[expected])
        predicted_entities = _entities(predicted_tags)
        expected_entities = _entities(gold_tags)
        tp += len(predicted_entities & expected_entities)
        fp += len(predicted_entities - expected_entities)
        fn += len(expected_entities - predicted_entities)
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    return {
        "precision": precision,
        "recall": recall,
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
    }
