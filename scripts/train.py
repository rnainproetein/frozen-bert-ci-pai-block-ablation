import argparse
import json
import os
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import sklearn
import torch
import torch.nn as nn
import transformers
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer
from tqdm import tqdm

from modeling_ablation import ABLATION_MAP, FEATURES, BertWithAblationClassifier


class CiPaiDataset(Dataset):
    def __init__(self, file_path, feature_name, tokenizer, max_length=384):
        self.data = []
        with open(file_path, "r", encoding="utf-8") as handle:
            for line in handle:
                self.data.append(json.loads(line))
        self.feature_name = feature_name
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        encoding = self.tokenizer(
            str(item[self.feature_name]),
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "id": torch.tensor(item.get("id", idx), dtype=torch.long),
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(item["label"], dtype=torch.long),
        }


def expected_calibration_error(labels, predictions, confidences, n_bins=10):
    labels = np.asarray(labels)
    predictions = np.asarray(predictions)
    confidences = np.asarray(confidences, dtype=np.float64)
    total = len(labels)
    if total == 0:
        return 0.0

    ece = 0.0
    for bin_index in range(n_bins):
        lower = bin_index / n_bins
        upper = (bin_index + 1) / n_bins
        if bin_index == n_bins - 1:
            in_bin = (confidences >= lower) & (confidences <= upper)
        else:
            in_bin = (confidences >= lower) & (confidences < upper)
        count = int(in_bin.sum())
        if count == 0:
            continue
        bin_accuracy = float((labels[in_bin] == predictions[in_bin]).mean())
        bin_confidence = float(confidences[in_bin].mean())
        ece += (count / total) * abs(bin_accuracy - bin_confidence)
    return float(ece)


def train_one_epoch(model, dataloader, optimizer, criterion, device, show_progress=False):
    model.train()
    total_loss = 0.0
    total_examples = 0
    iterator = tqdm(dataloader, desc="Training", leave=False, disable=not show_progress)
    for batch in iterator:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()
        logits = model(input_ids, attention_mask)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_examples += batch_size
    return total_loss / total_examples


def evaluate(model, dataloader, criterion, device, show_progress=False):
    model.eval()
    total_loss = 0.0
    total_examples = 0
    all_labels = []
    all_predictions = []
    all_confidences = []
    records = []

    iterator = tqdm(dataloader, desc="Evaluating", leave=False, disable=not show_progress)
    with torch.no_grad():
        for batch in iterator:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
            confidences, predictions = torch.softmax(logits, dim=-1).max(dim=-1)

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_examples += batch_size

            ids = batch["id"].cpu().tolist()
            batch_labels = labels.cpu().tolist()
            batch_predictions = predictions.cpu().tolist()
            batch_confidences = confidences.cpu().tolist()
            all_labels.extend(batch_labels)
            all_predictions.extend(batch_predictions)
            all_confidences.extend(batch_confidences)
            records.extend(
                {
                    "id": int(sample_id),
                    "label": int(label),
                    "prediction": int(prediction),
                    "confidence": float(confidence),
                }
                for sample_id, label, prediction, confidence in zip(
                    ids, batch_labels, batch_predictions, batch_confidences
                )
            )

    metrics = {
        "loss": float(total_loss / total_examples),
        "accuracy": float(accuracy_score(all_labels, all_predictions)),
        "macro_f1": float(
            f1_score(all_labels, all_predictions, average="macro", zero_division=0)
        ),
        "ece": expected_calibration_error(
            all_labels, all_predictions, all_confidences, n_bins=10
        ),
        "unique_predictions": int(len(set(all_predictions))),
        "samples": int(total_examples),
    }
    return metrics, records


def atomic_write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with open(temporary, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    os.replace(temporary, path)


def atomic_write_json(path, payload):
    atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def save_predictions(path, records):
    content = "".join(
        json.dumps(record, ensure_ascii=False) + "\n" for record in records
    )
    atomic_write_text(path, content)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature", required=True, choices=FEATURES)
    parser.add_argument("--ablation", required=True, choices=list(ABLATION_MAP))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model_path", default="bert-base-chinese")
    parser.add_argument("--data_dir", default="data/processed")
    parser.add_argument("--output_dir", default="results/runs")
    parser.add_argument("--max_length", type=int, default=384)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--dry_run_samples", type=int, default=50)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--require_cuda", action="store_true")
    parser.add_argument("--no_progress", action="store_true")
    parser.add_argument("--skip_existing", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    for name in ("max_length", "batch_size", "epochs", "dry_run_samples"):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name} must be positive")
    if args.learning_rate <= 0 or args.num_workers < 0:
        raise ValueError("learning rate must be positive and num_workers non-negative")
    if args.require_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this job but is not available")

    started = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()
    set_seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")

    model_path = Path(args.model_path).resolve()
    data_dir = Path(args.data_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    train_file = data_dir / "train.jsonl"
    val_file = data_dir / "val.jsonl"
    test_file = data_dir / "test.jsonl"
    label_file = data_dir / "label2id.json"
    for required_path in (model_path, train_file, val_file, test_file, label_file):
        if not required_path.exists():
            raise FileNotFoundError(required_path)

    run_name = f"{args.feature}_{args.ablation}_seed{args.seed}"
    result_file = output_dir / f"{run_name}.json"
    experiment_config = {
        "feature": args.feature,
        "ablation": args.ablation,
        "ablate_layers": ABLATION_MAP[args.ablation],
        "seed": args.seed,
        "model_path": str(model_path),
        "data_dir": str(data_dir),
        "max_length": args.max_length,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "dry_run": args.dry_run,
        "dry_run_samples": args.dry_run_samples if args.dry_run else None,
    }

    if args.skip_existing and result_file.exists():
        try:
            with open(result_file, "r", encoding="utf-8") as handle:
                existing = json.load(handle)
        except (OSError, json.JSONDecodeError):
            existing = None
        if (
            existing
            and existing.get("status") == "complete"
            and existing.get("experiment") == experiment_config
        ):
            print(f"Skipping complete run: {result_file}")
            return

    with open(label_file, "r", encoding="utf-8") as handle:
        label2id = json.load(handle)
    num_classes = len(label2id)

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    train_dataset = CiPaiDataset(train_file, args.feature, tokenizer, args.max_length)
    val_dataset = CiPaiDataset(val_file, args.feature, tokenizer, args.max_length)
    test_dataset = CiPaiDataset(test_file, args.feature, tokenizer, args.max_length)
    if args.dry_run:
        print(f"Dry Run Mode: using {args.dry_run_samples} samples per split")
        train_dataset.data = train_dataset.data[: args.dry_run_samples]
        val_dataset.data = val_dataset.data[: args.dry_run_samples]
        test_dataset.data = test_dataset.data[: args.dry_run_samples]

    loader_generator = torch.Generator()
    loader_generator.manual_seed(args.seed)
    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        generator=loader_generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    model = BertWithAblationClassifier(
        str(model_path), num_classes, ABLATION_MAP[args.ablation]
    ).to(device)
    if any(parameter.requires_grad for parameter in model.bert.parameters()):
        raise RuntimeError("Backbone freezing check failed")
    if not all(parameter.requires_grad for parameter in model.classifier.parameters()):
        raise RuntimeError("Classifier must be trainable")

    optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=args.learning_rate)
    criterion = nn.CrossEntropyLoss()
    show_progress = sys.stdout.isatty() and not args.no_progress

    print(
        f"Starting training: Feature={args.feature}, Ablation={args.ablation}, "
        f"Seed={args.seed}, Train={len(train_dataset)}, MaxLength={args.max_length}"
    )
    history = []
    best_f1 = float("-inf")
    best_epoch = 0
    best_classifier_state = None

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device, show_progress
        )
        val_metrics, _ = evaluate(
            model, val_loader, criterion, device, show_progress
        )
        epoch_record = {"epoch": epoch, "train_loss": train_loss, "val": val_metrics}
        history.append(epoch_record)
        print(
            f"Epoch {epoch}/{args.epochs} | Loss: {train_loss:.4f} | "
            f"Val Acc: {val_metrics['accuracy']:.4f} | "
            f"Val Macro-F1: {val_metrics['macro_f1']:.4f} | "
            f"Val ECE: {val_metrics['ece']:.4f}"
        )
        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            best_classifier_state = {
                key: value.detach().cpu().clone()
                for key, value in model.classifier.state_dict().items()
            }

    model.classifier.load_state_dict(best_classifier_state)
    model.to(device)
    best_val_metrics, val_predictions = evaluate(
        model, val_loader, criterion, device, show_progress
    )
    test_metrics, test_predictions = evaluate(
        model, test_loader, criterion, device, show_progress
    )

    predictions_dir = output_dir / "predictions"
    val_predictions_file = predictions_dir / f"{run_name}_val.jsonl"
    test_predictions_file = predictions_dir / f"{run_name}_test.jsonl"
    save_predictions(val_predictions_file, val_predictions)
    save_predictions(test_predictions_file, test_predictions)

    model_config = model.bert.config
    result = {
        "status": "complete",
        "feature": args.feature,
        "ablation": args.ablation,
        "seed": args.seed,
        "experiment": experiment_config,
        "arguments": vars(args),
        "data": {
            "train_samples": len(train_dataset),
            "val_samples": len(val_dataset),
            "test_samples": len(test_dataset),
            "num_classes": num_classes,
        },
        "model": {
            "model_type": model_config.model_type,
            "num_hidden_layers": model_config.num_hidden_layers,
            "hidden_size": model_config.hidden_size,
            "num_attention_heads": model_config.num_attention_heads,
            "backbone_frozen": True,
            "classifier": "nn.Linear",
        },
        "selection": {"metric": "val_macro_f1", "best_epoch": best_epoch},
        "history": history,
        "best_val": best_val_metrics,
        "test": test_metrics,
        "predictions": {
            "val": str(val_predictions_file),
            "test": str(test_predictions_file),
        },
        "software": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "device": str(device),
        "started_at_utc": started_at,
        "runtime_seconds": float(time.perf_counter() - started),
    }
    atomic_write_json(result_file, result)
    print(
        f"Best epoch: {best_epoch} | Test Acc: {test_metrics['accuracy']:.4f} | "
        f"Test Macro-F1: {test_metrics['macro_f1']:.4f} | "
        f"Test ECE: {test_metrics['ece']:.4f}"
    )
    print(f"Saved result to {result_file}")


if __name__ == "__main__":
    main()
