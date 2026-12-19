"""Train separate AraBERT models on approved data or explicit experimental weak labels."""

import argparse
import gc
import json
import os
import platform
import random
import re
from pathlib import Path

from src.evaluation.arabert_metrics import intent_metrics, slot_metrics
from src.models.arabert_data import (
    INTENT_LABELS,
    ROOT,
    SLOT_LABELS,
    SlotBoundaryAlignmentError,
    encode_record,
    load_approved,
    readiness,
)
from src.models.arabert_weak_data import EXPERIMENTAL_SCOPE, load_weak_candidate


MODEL_NAME = "aubmindlab/bert-base-arabertv02"
MODEL_REVISION = "016fb9d6768f522a59c6e0d2d5d5d43a4e1bff60"


def _seed(seed, torch):
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def _collate(items, tokenizer, task, torch):
    labels = [item["labels"] for item in items]
    inputs = [{key: value for key, value in item.items() if key != "labels"} for item in items]
    batch = tokenizer.pad(inputs, padding=True, return_tensors="pt")
    if task == "slot":
        length = batch["input_ids"].shape[1]
        if tokenizer.padding_side == "right":
            labels = [label + [-100] * (length - len(label)) for label in labels]
        else:
            labels = [[-100] * (length - len(label)) + label for label in labels]
    batch["labels"] = torch.tensor(labels, dtype=torch.long)
    return batch


def _evaluate(model, loader, device, task, torch):
    model.eval()
    predictions, gold = [], []
    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels")
            inputs = {key: value.to(device) for key, value in batch.items()}
            predicted = model(**inputs).logits.argmax(dim=-1).cpu().tolist()
            predictions.extend(predicted)
            gold.extend(labels.tolist())
    return intent_metrics(predictions, gold) if task == "intent" else slot_metrics(predictions, gold)


def _train_task(model, tokenizer, train_items, validation_items, task, config, model_dir, log_path, torch):
    from torch.utils.data import DataLoader

    _seed(config["seed"], torch)
    device = torch.device(config["device"])
    model.to(device)
    if config.get("experimental_weak_labels") and next(model.parameters()).device.type != device.type:
        raise RuntimeError("Model did not move to the requested device")
    collate = lambda items: _collate(items, tokenizer, task, torch)
    generator = torch.Generator().manual_seed(config["seed"])
    train_loader = DataLoader(
        train_items, batch_size=config["batch_size"], shuffle=True,
        generator=generator, collate_fn=collate,
    )
    validation_loader = DataLoader(
        validation_items, batch_size=config["batch_size"], shuffle=False, collate_fn=collate,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    best = None
    with log_path.open("x", encoding="utf-8", newline="\n") as log:
        for epoch in range(1, config["epochs"] + 1):
            model.train()
            loss_sum = 0.0
            for batch in train_loader:
                inputs = {key: value.to(device) for key, value in batch.items()}
                optimizer.zero_grad(set_to_none=True)
                loss = model(**inputs).loss
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite {task} loss at epoch {epoch}")
                if config.get("experimental_weak_labels") and loss.device.type != device.type:
                    raise RuntimeError(f"{task} loss was not calculated on {device.type}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), config["max_grad_norm"], error_if_nonfinite=True
                )
                optimizer.step()
                loss_sum += loss.item()
            metrics = _evaluate(model, validation_loader, device, task, torch)
            checkpoint = model_dir / f"epoch-{epoch:03d}"
            checkpoint.mkdir(parents=True, exist_ok=False)
            model.save_pretrained(checkpoint)
            tokenizer.save_pretrained(checkpoint)
            torch.save({
                "epoch": epoch,
                "optimizer": optimizer.state_dict(),
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                "loader_rng_state": generator.get_state(),
            }, checkpoint / "training_state.pt")
            entry = {
                "task": task,
                "epoch": epoch,
                "mean_batch_training_loss": loss_sum / len(train_loader),
                "validation": metrics,
                "checkpoint": str(checkpoint),
            }
            if config.get("experimental_weak_labels"):
                entry["metrics_scope"] = EXPERIMENTAL_SCOPE
                entry["device"] = str(device)
                if device.type == "cuda":
                    entry["gpu_peak_memory_bytes"] = torch.cuda.max_memory_allocated(device)
                    if not entry["gpu_peak_memory_bytes"]:
                        raise RuntimeError("No GPU memory was used during training")
            log.write(json.dumps(entry) + "\n")
            log.flush()
            score = metrics["macro_f1"] if task == "intent" else metrics["f1"]
            if best is None or score > best["score"]:
                best = {"epoch": epoch, "score": score, "checkpoint": str(checkpoint), "metrics": metrics}
                if config.get("experimental_weak_labels"):
                    best["metrics_scope"] = EXPERIMENTAL_SCOPE
    return best


def _encoded_records(records, tokenizer, max_length, task):
    items = []
    intent_to_id = {label: index for index, label in enumerate(INTENT_LABELS)}
    for record in records:
        features, slot_labels = encode_record(record, tokenizer, max_length)
        labels = intent_to_id[record.intent.value] if task == "intent" else slot_labels
        items.append({**features, "labels": labels})
    return items


def _encoded_weak_records(records, tokenizer, max_length, exclude_unalignable):
    encoded = {"intent": ([], []), "slot": ([], [])}
    exclusions = {"train": [], "validation": []}
    intent_to_id = {label: index for index, label in enumerate(INTENT_LABELS)}
    for record in records:
        split = record.split.value
        if split not in {"train", "validation"}:
            raise ValueError(f"Experimental input contains forbidden split: {split}")
        index = 0 if split == "train" else 1
        features, _ = encode_record(record.model_copy(update={"slots": []}), tokenizer, max_length)
        encoded["intent"][index].append({**features, "labels": intent_to_id[record.intent.value]})
        try:
            slot_features, labels = encode_record(record, tokenizer, max_length)
        except SlotBoundaryAlignmentError as error:
            if not exclude_unalignable:
                raise ValueError(
                    f"{error}. Experimental mode can explicitly exclude these records from the slot task "
                    "with --exclude-unalignable-slots."
                ) from error
            exclusions[split].append({"id": record.id, "reason": str(error)})
            continue
        encoded["slot"][index].append({**slot_features, "labels": labels})
    if any(not items for task in encoded.values() for items in task):
        raise ValueError("Both tasks require nonempty train and validation inputs")
    return encoded, exclusions


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-data", action="store_true", help="Check the selected data source only")
    parser.add_argument("--run-name", help="New experiment name; required for training")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument(
        "--experimental-weak-labels", action="store_true",
        help="Explicitly train on the separate weak-label candidate, not approved data",
    )
    parser.add_argument(
        "--exclude-unalignable-slots", action="store_true",
        help="In experimental mode, report and exclude subword-crossing records from the slot task only",
    )
    return parser


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    if (not 0 <= args.seed < 2 ** 32 or args.epochs < 1 or args.batch_size < 1 or args.max_length < 2
            or not 0 < args.learning_rate < float("inf")
            or not 0 <= args.weight_decay < float("inf")
            or not 0 < args.max_grad_norm < float("inf")):
        parser.error("Invalid training hyperparameters")
    if args.exclude_unalignable_slots and not args.experimental_weak_labels:
        parser.error("--exclude-unalignable-slots requires --experimental-weak-labels")
    if args.experimental_weak_labels:
        records, weak_info = load_weak_candidate()
        source_sha256 = weak_info["input_sha256"]
        gate = weak_info
    else:
        records, source_sha256 = load_approved()
        gate = readiness(records)
    print(json.dumps(gate, indent=2))
    if args.check_data:
        return 0 if args.experimental_weak_labels or gate["ready"] else 1
    if not args.experimental_weak_labels and not gate["ready"]:
        raise RuntimeError("Training blocked: approved-data minimums or intent coverage are not met")
    if not args.run_name or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_name):
        parser.error("Training requires a safe --run-name")

    root = Path(ROOT).resolve()
    mode_dir = "experimental_weak" if args.experimental_weak_labels else ""
    model_dir = root / "models" / "arabert" / mode_dir / args.run_name
    report_dir = root / "reports" / "arabert" / mode_dir / args.run_name
    for path in (model_dir, report_dir):
        if path.resolve() != path:
            raise ValueError(f"Experiment output cannot resolve through a symlink: {path}")
        if path.exists():
            raise FileExistsError(f"Experiment output already exists: {path}")

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    import torch
    import transformers
    import numpy
    import tokenizers
    from transformers import (
        AutoModelForSequenceClassification,
        AutoModelForTokenClassification,
        AutoTokenizer,
    )

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    config = vars(args).copy()
    config["device"] = device
    _seed(args.seed, torch)
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME, revision=MODEL_REVISION, use_fast=True, local_files_only=args.local_files_only,
    )
    if not tokenizer.is_fast:
        raise ValueError("The AraBERT tokenizer must support fast offset mapping")
    train_records = [record for record in records if record.split.value == "train"]
    validation_records = [record for record in records if record.split.value == "validation"]
    if args.experimental_weak_labels:
        encoded, exclusions = _encoded_weak_records(records, tokenizer, args.max_length, args.exclude_unalignable_slots)
        if load_weak_candidate()[1] != weak_info:
            raise RuntimeError("Weak-label dataset changed before training")
        print(json.dumps({
            "metrics_scope": EXPERIMENTAL_SCOPE,
            "task_counts": {task: {"train": len(items[0]), "validation": len(items[1])}
                            for task, items in encoded.items()},
            "slot_alignment_exclusions": {split: len(items) for split, items in exclusions.items()},
        }, indent=2))
    else:
        encoded = {
            task: (
                _encoded_records(train_records, tokenizer, args.max_length, task),
                _encoded_records(validation_records, tokenizer, args.max_length, task),
            )
            for task in ("intent", "slot")
        }
        if load_approved()[1] != source_sha256:
            raise RuntimeError("Approved dataset changed before training")
    model_dir.mkdir(parents=True, exist_ok=False)
    report_dir.mkdir(parents=True, exist_ok=False)
    metadata = {
        "status": "in_progress",
        "model_name": MODEL_NAME,
        "model_revision": MODEL_REVISION,
        "dataset_sha256": source_sha256,
        "data_gate": gate,
        "config": config,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "tokenizers_version": tokenizers.__version__,
        "numpy_version": numpy.__version__,
        "cuda_version": torch.version.cuda,
        "device_name": torch.cuda.get_device_name(0) if device == "cuda" else platform.processor(),
        "label_maps": {"intent": INTENT_LABELS, "slot": SLOT_LABELS},
        "preprocessing": "Project normalized_text only; offsets refer to normalized_text.",
        "tasks": {},
    }
    if args.experimental_weak_labels:
        metadata["metrics_scope"] = EXPERIMENTAL_SCOPE
        metadata["slot_alignment_exclusions"] = exclusions
        metadata["task_counts"] = {
            task: {"train": len(items[0]), "validation": len(items[1])}
            for task, items in encoded.items()
        }
    metadata_path = report_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    for task, model_class, labels in (
        ("intent", AutoModelForSequenceClassification, INTENT_LABELS),
        ("slot", AutoModelForTokenClassification, SLOT_LABELS),
    ):
        _seed(args.seed, torch)
        model = model_class.from_pretrained(
            MODEL_NAME, revision=MODEL_REVISION, local_files_only=args.local_files_only,
            num_labels=len(labels),
            id2label={index: label for index, label in enumerate(labels)},
            label2id={label: index for index, label in enumerate(labels)},
        )
        if args.max_length > model.config.max_position_embeddings:
            raise ValueError("max_length exceeds the model's positional embedding limit")
        metadata["tasks"][task] = _train_task(
            model, tokenizer, *encoded[task], task, config,
            model_dir / task, report_dir / f"{task}_training.jsonl", torch,
        )
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
    metadata["status"] = "completed"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Experiment metadata: {metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
