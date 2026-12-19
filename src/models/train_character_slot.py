"""Train one experimental weak-label character slot model; never read test data."""

import argparse
import json
import os
import re
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

from src.models.arabert_data import ROOT, SLOT_LABELS
from src.models.arabert_weak_data import EXPERIMENTAL_SCOPE, load_weak_candidate
from src.models.character_bio import MAX_CHARACTERS, MAX_TOKENS, build_character_bio, map_characters
from src.models.character_slot_model import (
    IGNORE_INDEX,
    CharacterSlotModel,
    build_character_vocabulary,
    decode_character_logits,
    encode_character_targets,
)
from src.models.train_arabert import MODEL_NAME, MODEL_REVISION, _seed


SEED = 42
BATCH_SIZE = 4
LEARNING_RATE = 0.001
EXPERIMENT_LABEL = "EXPERIMENTAL / WEAK-LABEL; NOT A HUMAN-VERIFIED BENCHMARK"


def split_records(records):
    """Reject unexpected splits before using records for training or validation."""
    splits = {"train": [], "validation": []}
    for record in records:
        split = record.split.value
        if split not in splits:
            raise ValueError(f"Forbidden input split: {split}")
        splits[split].append(record)
    if not all(splits.values()):
        raise ValueError("Both train and validation must contain records")
    return splits["train"], splits["validation"]


def encode_records(records, tokenizer):
    """Validate all records before training; retain untruncated token metadata."""
    if not tokenizer.is_fast:
        raise ValueError("A fast tokenizer is required")
    encoded = []
    for record in records:
        text = record.normalized_text
        if len(text) > MAX_CHARACTERS:
            raise ValueError(f"Record {record.id} exceeds the 512-character limit")
        tokens = tokenizer(
            text,
            add_special_tokens=True,
            truncation=False,
            return_offsets_mapping=True,
            return_special_tokens_mask=True,
        )
        input_ids = tokens["input_ids"]
        attention = tokens["attention_mask"]
        offsets = tokens["offset_mapping"]
        special_mask = tokens["special_tokens_mask"]
        if len(input_ids) > MAX_TOKENS:
            raise ValueError(f"Record {record.id} exceeds the 128-token limit")
        if len(input_ids) != len(attention) or len(input_ids) != len(offsets):
            raise ValueError(f"Token metadata length mismatch for record {record.id}")
        map_characters(text, offsets, special_mask, attention)
        build_character_bio(text, record.slots)
        encoded.append({
            "record": record,
            "input_ids": list(input_ids),
            "attention_mask": list(attention),
            "offsets": [tuple(offset) for offset in offsets],
            "special_mask": list(special_mask),
        })
    return encoded


def collate_records(items, tokenizer):
    features = [
        {"input_ids": item["input_ids"], "attention_mask": item["attention_mask"]}
        for item in items
    ]
    padded = tokenizer.pad(features, padding=True, return_tensors="pt")
    width = padded["input_ids"].shape[1]
    if width > MAX_TOKENS or tokenizer.padding_side not in {"left", "right"}:
        raise ValueError("Invalid padded token width or padding side")
    offsets, special = [], []
    for item in items:
        padding = width - len(item["input_ids"])
        if padding < 0:
            raise ValueError("Tokenizer unexpectedly shortened a token sequence")
        pad_offsets, pad_special = [(0, 0)] * padding, [1] * padding
        if tokenizer.padding_side == "left":
            offsets.append(pad_offsets + item["offsets"])
            special.append(pad_special + item["special_mask"])
        else:
            offsets.append(item["offsets"] + pad_offsets)
            special.append(item["special_mask"] + pad_special)
    texts = [item["record"].normalized_text for item in items]
    slots = [item["record"].slots for item in items]
    labels, character_mask = encode_character_targets(texts, slots)
    return {
        "texts": texts,
        "input_ids": padded["input_ids"],
        "attention_mask": padded["attention_mask"],
        "offsets": offsets,
        "special_mask": special,
        "labels": labels,
        "character_mask": character_mask,
        "slots": slots,
    }


def exact_entity_metrics(predictions, gold):
    """Micro-average exact (type, start, end) entities per message."""
    if not gold or len(predictions) != len(gold):
        raise ValueError("Predictions and nonempty gold must have matching lengths")
    tp = fp = fn = 0
    for predicted, expected in zip(predictions, gold):
        predicted_set = {(slot["name"], slot["start"], slot["end"]) for slot in predicted}
        expected_set = {(slot.name.value, slot.start, slot.end) for slot in expected}
        if len(predicted_set) != len(predicted) or len(expected_set) != len(expected):
            raise ValueError("Duplicate entity in evaluation")
        tp += len(predicted_set & expected_set)
        fp += len(predicted_set - expected_set)
        fn += len(expected_set - predicted_set)
    return {
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
    }


def evaluate_validation(model, loader, device):
    model.eval()
    predictions, gold = [], []
    with torch.inference_mode():
        for batch in loader:
            logits, mask = model(
                batch["texts"], batch["input_ids"].to(device), batch["attention_mask"].to(device),
                batch["offsets"], batch["special_mask"],
            )
            if not torch.equal(mask.cpu(), batch["character_mask"]):
                raise ValueError("Character mask differs from validation targets")
            predictions.extend(decode_character_logits(batch["texts"], logits, mask))
            gold.extend(batch["slots"])
    return exact_entity_metrics(predictions, gold)


def select_best(best, epoch, metrics, model):
    """Keep the earliest epoch with the highest validation entity F1."""
    f1 = metrics["f1"]
    if not 0 <= f1 <= 1:
        raise ValueError("Validation entity F1 must be between zero and one")
    if best is not None and f1 <= best["metrics"]["f1"]:
        return best
    return {
        "epoch": epoch,
        "metrics": dict(metrics),
        "state": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
    }


def save_checkpoint(path, model, tokenizer, state, metadata):
    """Save a new standalone checkpoint without overwriting existing files."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    model.encoder.config.save_pretrained(path)
    tokenizer.save_pretrained(path)
    torch.save(state, path / "character_model_state.pt")
    with (path / "character_vocabulary.json").open("x", encoding="utf-8") as file:
        json.dump(dict(model.vocabulary), file, ensure_ascii=False, indent=2)
        file.write("\n")
    with (path / "metadata.json").open("x", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)
        file.write("\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True, help="New experimental run directory name")
    parser.add_argument("--epochs", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_name):
        parser.error("Run name must contain only letters, digits, dot, underscore or hyphen")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this experimental run")
    device = torch.device("cuda")
    _seed(SEED, torch)

    root = Path(ROOT).resolve()
    model_dir = root / "models" / "arabert" / "experimental_weak" / args.run_name
    report_dir = root / "reports" / "arabert" / "experimental_weak" / args.run_name
    for path in (model_dir, report_dir):
        if path.resolve() != path:
            raise ValueError("Experimental output must not resolve through a symlink")
        if path.exists():
            raise FileExistsError(f"Experimental output already exists: {path}")

    records, provenance = load_weak_candidate()
    train_records, validation_records = split_records(records)
    if (len(train_records), len(validation_records)) != (1272, 251):
        raise ValueError("Unexpected weak-label train/validation counts")
    vocabulary = build_character_vocabulary([record.normalized_text for record in train_records])
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME, revision=MODEL_REVISION, use_fast=True, local_files_only=True,
    )
    train_items = encode_records(train_records, tokenizer)
    validation_items = encode_records(validation_records, tokenizer)
    if load_weak_candidate()[1] != provenance:
        raise RuntimeError("Weak-label inputs changed before training")

    encoder = AutoModel.from_pretrained(MODEL_NAME, revision=MODEL_REVISION, local_files_only=True)
    if encoder.config.max_position_embeddings < MAX_TOKENS:
        raise ValueError("Encoder position limit is below 128")
    model = CharacterSlotModel(encoder, vocabulary).to(device)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE)
    generator = torch.Generator().manual_seed(SEED)
    collate = lambda items: collate_records(items, tokenizer)
    train_loader = DataLoader(
        train_items, batch_size=BATCH_SIZE, shuffle=True, generator=generator, collate_fn=collate,
    )
    validation_loader = DataLoader(
        validation_items, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate,
    )
    model_dir.mkdir(parents=True, exist_ok=False)
    report_dir.mkdir(parents=True, exist_ok=False)
    print(f"{EXPERIMENT_LABEL}; train={len(train_records)} validation={len(validation_records)}", flush=True)
    best = None
    with (report_dir / "training.jsonl").open("x", encoding="utf-8") as log:
        for epoch in range(1, args.epochs + 1):
            model.train()
            if model.encoder.training or any(parameter.requires_grad for parameter in model.encoder.parameters()):
                raise RuntimeError("Encoder must remain frozen and in evaluation mode")
            total_loss = 0.0
            for batch in train_loader:
                optimizer.zero_grad(set_to_none=True)
                logits, mask = model(
                    batch["texts"], batch["input_ids"].to(device), batch["attention_mask"].to(device),
                    batch["offsets"], batch["special_mask"],
                )
                if not torch.equal(mask.cpu(), batch["character_mask"]):
                    raise ValueError("Character mask differs from training targets")
                labels = batch["labels"].to(device)
                loss = F.cross_entropy(logits.reshape(-1, len(SLOT_LABELS)), labels.reshape(-1),
                                       ignore_index=IGNORE_INDEX)
                if not torch.isfinite(loss).item():
                    raise RuntimeError(f"Nonfinite training loss at epoch {epoch}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
                optimizer.step()
                total_loss += loss.item()
            metrics = evaluate_validation(model, validation_loader, device)
            entry = {
                "scope": EXPERIMENT_LABEL,
                "epoch": epoch,
                "train_loss": total_loss / len(train_loader),
                "validation_exact_character_entities": metrics,
            }
            log.write(json.dumps(entry) + "\n")
            log.flush()
            print(json.dumps(entry), flush=True)
            best = select_best(best, epoch, metrics, model)

    if load_weak_candidate()[1] != provenance:
        raise RuntimeError("Weak-label inputs changed during training")
    metadata = {
        "format": "character_slot_experimental_weak_v1",
        "scope": EXPERIMENT_LABEL,
        "metrics_scope": EXPERIMENTAL_SCOPE,
        "selection_split": "validation",
        "selection_metric": "exact_character_entity_f1",
        "selected_epoch": best["epoch"],
        "validation_metrics": best["metrics"],
        "train_count": len(train_records),
        "validation_count": len(validation_records),
        "seed": SEED,
        "epochs": args.epochs,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "encoder_model": MODEL_NAME,
        "encoder_revision": MODEL_REVISION,
        "encoder_frozen": True,
        "label_order": SLOT_LABELS,
        "architecture": {
            "hidden_size": 768, "character_embedding": 32, "position_embedding": 16,
            "position_buckets": 34, "coverage_flag": 1, "feature_size": 817,
            "mlp_hidden": 128, "labels": 17, "max_tokens": MAX_TOKENS,
            "max_characters": MAX_CHARACTERS,
        },
        "provenance": provenance,
        "preprocessing": "Project normalized_text; character offsets are Python code points.",
    }
    checkpoint = model_dir / "best"
    save_checkpoint(checkpoint, model, tokenizer, best["state"], metadata)
    print(f"Selected epoch {best['epoch']}; experimental validation F1={best['metrics']['f1']:.6f}", flush=True)
    print(f"Checkpoint: {checkpoint}", flush=True)
    print(f"Training log: {report_dir / 'training.jsonl'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
