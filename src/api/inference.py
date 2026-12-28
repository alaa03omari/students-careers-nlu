"""Local-only experimental AraBERT inference."""

import json
import math
import os
import re
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoModelForTokenClassification, AutoTokenizer

from src.data.normalization import normalize_text
from src.api.qwen import predict_qwen
from src.evaluation.arabert_metrics import _entities
from src.evaluation.compare_intents import checkpoint_labels
from src.models.arabert_data import ROOT, SLOT_LABELS
from src.models.character_bio import MAX_CHARACTERS
from src.models.character_slot_model import CharacterSlotModel, decode_character_logits


MAX_LENGTH = 128
CHECKPOINT_ROOT = ROOT / "models" / "arabert" / "experimental_weak" / "weak-full-seed42-cuda-01"
INTENT_CHECKPOINT = CHECKPOINT_ROOT / "intent" / "epoch-003"
SLOT_CHECKPOINT = CHECKPOINT_ROOT / "slot" / "epoch-002"
CHARACTER_CHECKPOINT_ENV = "ARABERT_CHARACTER_SLOT_CHECKPOINT"
CHARACTER_ARCHITECTURE = {
    "hidden_size": 768, "character_embedding": 32, "position_embedding": 16,
    "position_buckets": 34, "coverage_flag": 1, "feature_size": 817,
    "mlp_hidden": 128, "labels": 17, "max_tokens": 128, "max_characters": 512,
}
CHARACTER_ASSETS = (
    "metadata.json", "character_vocabulary.json", "character_model_state.pt", "config.json",
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt",
)


class InvalidInputError(ValueError):
    """Input is empty after normalization or exceeds the model limit."""


def _read_checkpoint_json(path):
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate key in checkpoint JSON: {key}")
            result[key] = value
        return result

    def reject_constant(value):
        raise ValueError(f"Invalid checkpoint JSON number: {value}")

    with path.open(encoding="utf-8") as file:
        return json.load(file, object_pairs_hook=unique_pairs, parse_constant=reject_constant)


def validate_character_metadata(metadata):
    """Reject incompatible or incomplete version-one experimental checkpoints."""
    required = {
        "format", "scope", "metrics_scope", "selection_split", "selection_metric", "selected_epoch",
        "validation_metrics", "train_count", "validation_count", "seed", "epochs", "batch_size",
        "learning_rate", "device", "device_name", "encoder_model", "encoder_revision", "encoder_frozen",
        "label_order", "architecture", "provenance", "preprocessing",
    }
    if not isinstance(metadata, dict) or set(metadata) != required:
        raise ValueError("Invalid character checkpoint metadata fields")
    expected = {
        "format": "character_slot_experimental_weak_v1",
        "scope": "EXPERIMENTAL / WEAK-LABEL; NOT A HUMAN-VERIFIED BENCHMARK",
        "metrics_scope": "experimental_weak_supervision",
        "selection_split": "validation",
        "selection_metric": "exact_character_entity_f1",
        "encoder_model": "aubmindlab/bert-base-arabertv02",
        "encoder_revision": "016fb9d6768f522a59c6e0d2d5d5d43a4e1bff60",
        "preprocessing": "Project normalized_text; character offsets are Python code points.",
    }
    if any(metadata[key] != value for key, value in expected.items()) or metadata["encoder_frozen"] is not True:
        raise ValueError("Incompatible character checkpoint metadata")
    if metadata["label_order"] != SLOT_LABELS:
        raise ValueError("Character checkpoint label order is incompatible")
    architecture = metadata["architecture"]
    if (not isinstance(architecture, dict) or set(architecture) != set(CHARACTER_ARCHITECTURE)
            or any(type(architecture[key]) is not int or architecture[key] != value
                   for key, value in CHARACTER_ARCHITECTURE.items())):
        raise ValueError("Character checkpoint architecture is incompatible")
    for key in ("selected_epoch", "epochs", "train_count", "validation_count", "batch_size"):
        if type(metadata[key]) is not int or metadata[key] < 1:
            raise ValueError(f"Invalid character checkpoint {key}")
    if (metadata["selected_epoch"] > metadata["epochs"] or type(metadata["seed"]) is not int
            or metadata["seed"] < 0):
        raise ValueError("Invalid character checkpoint epoch or seed")
    if (type(metadata["learning_rate"]) not in (int, float)
            or not math.isfinite(metadata["learning_rate"]) or metadata["learning_rate"] <= 0):
        raise ValueError("Invalid character checkpoint learning rate")
    if any(not isinstance(metadata[key], str) or not metadata[key] for key in ("device", "device_name")):
        raise ValueError("Invalid character checkpoint training device")
    metrics = metadata["validation_metrics"]
    if not isinstance(metrics, dict) or set(metrics) != {
        "precision", "recall", "f1", "true_positives", "false_positives", "false_negatives"
    }:
        raise ValueError("Invalid character checkpoint validation metrics")
    for key in ("precision", "recall", "f1"):
        if type(metrics[key]) not in (int, float) or not math.isfinite(metrics[key]) or not 0 <= metrics[key] <= 1:
            raise ValueError("Invalid character checkpoint validation metrics")
    for key in ("true_positives", "false_positives", "false_negatives"):
        if type(metrics[key]) is not int or metrics[key] < 0:
            raise ValueError("Invalid character checkpoint validation counts")
    tp, fp, fn = (metrics[key] for key in ("true_positives", "false_positives", "false_negatives"))
    calculated = {
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    }
    if any(not math.isclose(metrics[key], value, rel_tol=1e-12, abs_tol=1e-12)
           for key, value in calculated.items()):
        raise ValueError("Character checkpoint validation metrics do not match counts")
    provenance = metadata["provenance"]
    if (not isinstance(provenance, dict) or set(provenance) != {
            "scope", "dataset", "manifest_sha256", "input_sha256", "counts", "limitations"
    } or provenance.get("scope") != "experimental_weak_supervision"):
        raise ValueError("Invalid character checkpoint provenance")
    if not isinstance(provenance.get("dataset"), str) or not provenance["dataset"]:
        raise ValueError("Invalid character checkpoint provenance dataset")
    hashes = provenance.get("input_sha256")
    if not isinstance(hashes, dict) or set(hashes) != {"train.jsonl", "validation.jsonl", "provenance.jsonl"}:
        raise ValueError("Invalid character checkpoint provenance inputs")
    for value in [provenance.get("manifest_sha256"), *hashes.values()]:
        if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
            raise ValueError("Invalid character checkpoint provenance hash")
    counts = provenance.get("counts")
    if not isinstance(counts, dict) or set(counts) != {"train", "validation"}:
        raise ValueError("Invalid character checkpoint provenance counts")
    count_keys = {
        "count", "human_approved_recorded_or_legacy", "unreviewed", "ai_generated",
        "legacy_origin_unknown", "placeholder_reviewer_identity",
    }
    for split in ("train", "validation"):
        row = counts[split]
        if (not isinstance(row, dict) or set(row) != count_keys
                or any(type(value) is not int or value < 0 for value in row.values())
                or row["count"] != metadata[f"{split}_count"]
                or row["human_approved_recorded_or_legacy"] + row["unreviewed"] != row["count"]
                or row["ai_generated"] + row["legacy_origin_unknown"] != row["count"]
                or row["placeholder_reviewer_identity"] > row["human_approved_recorded_or_legacy"]):
            raise ValueError("Invalid character checkpoint provenance counts")
    if (not isinstance(provenance.get("limitations"), list) or not provenance["limitations"]
            or any(not isinstance(item, str) or not item for item in provenance["limitations"])):
        raise ValueError("Invalid character checkpoint provenance limitations")


def load_character_checkpoint(path):
    """Load a complete, local-only character checkpoint without pretrained downloads."""
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(f"Character checkpoint directory not found: {path}")
    for name in CHARACTER_ASSETS:
        if not (path / name).is_file():
            raise FileNotFoundError(f"Character checkpoint asset missing: {name}")
    metadata = _read_checkpoint_json(path / "metadata.json")
    validate_character_metadata(metadata)
    vocabulary = _read_checkpoint_json(path / "character_vocabulary.json")
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        if not isinstance(_read_checkpoint_json(path / name), dict):
            raise ValueError(f"Invalid character checkpoint JSON object: {name}")
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    if (config.model_type != "bert" or config.hidden_size != CHARACTER_ARCHITECTURE["hidden_size"]
            or type(config.max_position_embeddings) is not int or config.max_position_embeddings < MAX_LENGTH
            or type(config.vocab_size) is not int or config.vocab_size < 1):
        raise ValueError("Character encoder configuration is incompatible")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
    if (not tokenizer.is_fast or tokenizer.pad_token_id != config.pad_token_id
            or len(tokenizer) != config.vocab_size or any(
                type(token_id) is not int or not 0 <= token_id < config.vocab_size
                for token_id in (tokenizer.pad_token_id, tokenizer.unk_token_id,
                                 tokenizer.cls_token_id, tokenizer.sep_token_id)
            )):
        raise ValueError("Character checkpoint tokenizer is incompatible")
    lines = (path / "vocab.txt").read_text(encoding="utf-8").splitlines()
    if tokenizer.get_vocab() != {token: index for index, token in enumerate(lines)}:
        raise ValueError("Character checkpoint tokenizer vocabulary is inconsistent")
    model = CharacterSlotModel(AutoModel.from_config(config), vocabulary)
    state = torch.load(path / "character_model_state.pt", map_location="cpu", weights_only=True)
    expected_state = model.state_dict()
    if not isinstance(state, dict) or set(state) != set(expected_state):
        raise ValueError("Character checkpoint state keys are incompatible")
    for key, expected_tensor in expected_state.items():
        value = state[key]
        if (not isinstance(value, torch.Tensor) or value.shape != expected_tensor.shape
                or value.dtype != expected_tensor.dtype or not torch.isfinite(value).all().item()):
            raise ValueError(f"Invalid character checkpoint tensor: {key}")
    model.load_state_dict(state, strict=True)
    return tokenizer, model


def slot_checkpoint_labels(config):
    """Validate checkpoint BIO mappings without assuming a label order."""
    ids, labels = config.get("id2label"), config.get("label2id")
    if not isinstance(ids, dict) or not isinstance(labels, dict):
        raise ValueError("Slot checkpoint is missing label mappings")
    mapping = {}
    for key, label in ids.items():
        if type(key) is int and key >= 0:
            index = key
        elif isinstance(key, str) and key.isascii() and key.isdigit() and str(int(key)) == key:
            index = int(key)
        else:
            raise ValueError("Invalid slot checkpoint label ID")
        if index in mapping or not isinstance(label, str):
            raise ValueError("Invalid or duplicate slot checkpoint label")
        mapping[index] = label
    if set(mapping) != set(range(len(SLOT_LABELS))) or set(mapping.values()) != set(SLOT_LABELS):
        raise ValueError("Slot checkpoint labels differ from the BIO taxonomy")
    if set(labels) != set(SLOT_LABELS) or any(
        type(labels[label]) is not int or labels[label] != index for index, label in mapping.items()
    ):
        raise ValueError("Slot checkpoint label mappings are not inverses")
    return mapping


def decode_slots(text, tags, offsets):
    if len(tags) != len(offsets):
        raise ValueError("Slot tags and offsets have different lengths")
    filtered_tags, filtered_offsets = [], []
    for tag, (start, end) in zip(tags, offsets):
        if start == end == 0:
            continue
        if not 0 <= start < end <= len(text):
            raise ValueError("Invalid tokenizer offsets")
        if filtered_offsets and start < filtered_offsets[-1][1]:
            raise ValueError("Overlapping or unordered tokenizer offsets")
        filtered_tags.append(tag)
        filtered_offsets.append((start, end))
    slots = []
    for name, first, last in sorted(_entities(filtered_tags), key=lambda item: item[1]):
        start, end = filtered_offsets[first][0], filtered_offsets[last - 1][1]
        slots.append({"name": name, "value": text[start:end], "start": start, "end": end})
    return slots


def decode_slots_orphan_i_as_o_experimental(text, tags, offsets):
    """Decode after replacing originally orphan I-tags with O.

    Compare against the previous original non-special tag, not a modified tag.
    Explicit opt-in only; default inference continues to use decode_slots.
    """
    if len(tags) != len(offsets):
        raise ValueError("Slot tags and offsets have different lengths")
    candidate_tags = []
    previous_tag = None
    for tag, (start, end) in zip(tags, offsets):
        if start == end == 0:
            candidate_tags.append(tag)
            continue
        if tag.startswith("I-") and previous_tag not in (f"B-{tag[2:]}", tag):
            candidate_tags.append("O")
        else:
            candidate_tags.append(tag)
        previous_tag = tag
    return decode_slots(text, candidate_tags, offsets)


class AraBertInference:
    def __init__(self, device, intent_tokenizer, slot_tokenizer, intent_model, slot_model, character_slot=False):
        self.device = device
        self.intent_tokenizer = intent_tokenizer
        self.slot_tokenizer = slot_tokenizer
        self.intent_model = intent_model
        self.slot_model = slot_model
        self.character_slot = character_slot
        self.intent_labels = checkpoint_labels(intent_model.config.to_dict())
        self.slot_labels = {} if character_slot else slot_checkpoint_labels(slot_model.config.to_dict())
        if not intent_tokenizer.is_fast or not slot_tokenizer.is_fast:
            raise ValueError("Both checkpoints require fast tokenizers")
        slot_config = slot_model.encoder.config if character_slot else slot_model.config
        if any(config.max_position_embeddings < MAX_LENGTH for config in (intent_model.config, slot_config)):
            raise ValueError("Checkpoint position limit is below the training maximum")

    @classmethod
    def load(cls, device, intent_path=INTENT_CHECKPOINT, slot_path=SLOT_CHECKPOINT):
        if device not in {"cpu", "cuda"}:
            raise ValueError("Device must be cpu or cuda")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        character_path = os.environ.get(CHARACTER_CHECKPOINT_ENV)
        if character_path is not None and not character_path.strip():
            raise ValueError(f"{CHARACTER_CHECKPOINT_ENV} must name a checkpoint directory")
        for path in (Path(intent_path), Path(character_path) if character_path is not None else Path(slot_path)):
            if not path.is_dir():
                raise FileNotFoundError(f"Checkpoint directory not found: {path}")
        intent_tokenizer = AutoTokenizer.from_pretrained(intent_path, local_files_only=True, use_fast=True)
        intent_model = AutoModelForSequenceClassification.from_pretrained(intent_path, local_files_only=True)
        if character_path is None:
            slot_tokenizer = AutoTokenizer.from_pretrained(slot_path, local_files_only=True, use_fast=True)
            slot_model = AutoModelForTokenClassification.from_pretrained(slot_path, local_files_only=True)
        else:
            slot_tokenizer, slot_model = load_character_checkpoint(character_path)
        service = cls(device, intent_tokenizer, slot_tokenizer, intent_model, slot_model,
                      character_slot=character_path is not None)
        for model in (intent_model, slot_model):
            model.to(device)
            model.eval()
        return service

    def predict(self, text):
        normalized = normalize_text(text)
        if not normalized:
            raise InvalidInputError("Text is empty after normalization")
        if self.character_slot and len(normalized) > MAX_CHARACTERS:
            raise InvalidInputError(f"Text exceeds the {MAX_CHARACTERS}-character limit")
        intent_inputs = self.intent_tokenizer(normalized, return_tensors="pt", truncation=False)
        slot_kwargs = {"return_tensors": "pt", "return_offsets_mapping": True, "truncation": False}
        if self.character_slot:
            slot_kwargs["return_special_tokens_mask"] = True
        slot_inputs = self.slot_tokenizer(normalized, **slot_kwargs)
        offsets = slot_inputs.pop("offset_mapping")[0].tolist()
        special_mask = slot_inputs.pop("special_tokens_mask")[0].tolist() if self.character_slot else None
        if any(inputs["input_ids"].shape[1] > MAX_LENGTH for inputs in (intent_inputs, slot_inputs)):
            raise InvalidInputError(f"Text exceeds the {MAX_LENGTH}-token limit")
        with torch.inference_mode():
            intent_logits = self.intent_model(**{key: value.to(self.device) for key, value in intent_inputs.items()}).logits
            if tuple(intent_logits.shape) != (1, len(self.intent_labels)):
                raise ValueError("Unexpected intent model output shape")
            intent_id = int(intent_logits.argmax(dim=-1).item())
            if self.character_slot:
                slot_logits, character_mask = self.slot_model(
                    [normalized], slot_inputs["input_ids"].to(self.device),
                    slot_inputs["attention_mask"].to(self.device), [offsets], [special_mask],
                )
                slots = decode_character_logits([normalized], slot_logits, character_mask)[0]
            else:
                slot_logits = self.slot_model(**{key: value.to(self.device) for key, value in slot_inputs.items()}).logits
                if tuple(slot_logits.shape) != (1, len(offsets), len(self.slot_labels)):
                    raise ValueError("Unexpected slot model output shape")
                slot_ids = slot_logits.argmax(dim=-1)[0].tolist()
                slots = decode_slots(normalized, [self.slot_labels[index] for index in slot_ids], offsets)
        return {
            "normalized_text": normalized,
            "intent": self.intent_labels[intent_id],
            "slots": slots,
        }


class ModelParser:
    def __init__(self, arabert):
        self.arabert = arabert

    def parse(self, text, model):
        normalized = normalize_text(text)
        if not normalized:
            raise InvalidInputError("Text is empty after normalization")
        if model == "arabert":
            return self.arabert.predict(normalized)
        if model == "qwen":
            return predict_qwen(normalized)
        raise ValueError("Unsupported model")
