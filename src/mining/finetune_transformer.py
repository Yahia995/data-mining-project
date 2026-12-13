"""Fine-tune MARBERTv2 / DarijaBERT for Algerian Darija emotion detection.

Phase 4 upgrade (accuracy-focused):
- Tries UBC-NLP/MARBERTv2 (primary) and SI2M-Lab/DarijaBERT (fallback), keeps the best.
- Reads data/processed/{train,val,test}.csv (text_clean, emotion).
- Tokenizes with max_length=128 and sweeps a finer learning-rate grid
  {3e-5, 4e-5, 5e-5, 6e-5}.
- Applies balanced class weights (computed from train distribution) so minority
  emotions (anger, disgust) get a stronger gradient signal.
- Uses HuggingFace Trainer with eval_strategy="epoch", save_strategy="epoch",
  load_best_model_at_end=True, metric_for_best_model="f1_macro".
- Saves the best checkpoint to models/marbertv2_best/ and logs each run to
  docs/experiments/experiment_log.csv (EXP-012 / EXP-013 / ...).

Usage
-----
    python -m src.mining.finetune_transformer
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import random
import shutil
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from src.evaluation.evaluate import compute_metrics, generate_classification_report

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

PRIMARY_MODEL = "UBC-NLP/MARBERTv2"
FALLBACK_MODEL = "SI2M-Lab/DarijaBERT"
DEFAULT_LRS: Tuple[float, ...] = (3e-5, 4e-5, 5e-5, 6e-5)
DEFAULT_EPOCHS = 5
DEFAULT_MAX_LENGTH = 128


def set_all_seeds(seed: int = 42) -> None:
    """Set Python, NumPy, PyTorch, and Transformers random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    set_seed(seed)


def _load_tokenizer_and_model_name(
    model_names: Sequence[str],
) -> Tuple[Any, str]:
    """Load tokenizer for the first available candidate model name."""
    last_exc: Optional[Exception] = None
    for candidate in model_names:
        try:
            logger.info("Loading tokenizer for %s...", candidate)
            tokenizer = AutoTokenizer.from_pretrained(candidate)
            return tokenizer, candidate
        except Exception as exc:
            last_exc = exc
            logger.warning("Failed to load %s (%s). Trying next...", candidate, exc)
    raise RuntimeError(
        f"Could not load any candidate model ({list(model_names)}). Last error: {last_exc}"
    )


def _prepare_hf_dataset(
    df: pd.DataFrame,
    tokenizer: Any,
    label2id: Dict[str, int],
    text_col: str = "text_clean",
    label_col: str = "emotion",
    max_length: int = 128,
) -> Dataset:
    """Convert a processed split DataFrame into a tokenized HuggingFace Dataset."""
    texts = df[text_col].fillna("").astype(str).tolist()
    labels = [label2id[str(lbl)] for lbl in df[label_col].astype(str).tolist()]
    ds = Dataset.from_dict({"text": texts, "label": labels})
    ds = ds.map(
        lambda batch: tokenizer(batch["text"], truncation=True, max_length=max_length),
        batched=True,
        remove_columns=["text"],
    )
    return ds


def _upsert_experiment_log(exp_log_path: str, new_row: Dict[str, Any]) -> None:
    """Insert or update an experiment row in docs/experiments/experiment_log.csv."""
    os.makedirs(os.path.dirname(exp_log_path), exist_ok=True)
    rows: List[Dict[str, Any]] = []
    fieldnames = list(new_row.keys())

    if os.path.exists(exp_log_path):
        with open(exp_log_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames:
                fieldnames = list(reader.fieldnames)
            for row in reader:
                if row.get("exp_id") != new_row["exp_id"]:
                    rows.append(row)

    rows.append(new_row)
    with open(exp_log_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


class WeightedLossTrainer(Trainer):
    """Trainer that applies balanced class weights to the cross-entropy loss."""

    def __init__(self, class_weights: Optional[torch.Tensor] = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.class_weights = class_weights
        self._weighted_loss_fn: Optional[nn.CrossEntropyLoss] = None
        if class_weights is not None:
            self._weighted_loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    def compute_loss(
        self,
        model: Any,
        inputs: Dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: Optional[int] = None,
    ) -> Any:
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        if self._weighted_loss_fn is not None and labels is not None:
            weight = self._weighted_loss_fn.weight
            if weight is not None and weight.device != logits.device:
                self._weighted_loss_fn.weight = weight.to(logits.device)
            loss = self._weighted_loss_fn(
                logits.view(-1, logits.shape[-1]), labels.view(-1)
            )
        else:
            loss = outputs.loss
        return (loss, outputs) if return_outputs else loss


def finetune_transformer(
    processed_dir: str = "data/processed",
    output_dir: str = "models/marbertv2_best",
    exp_log_path: str = "docs/experiments/experiment_log.csv",
    model_names: Sequence[str] = (PRIMARY_MODEL, FALLBACK_MODEL),
    learning_rates: Sequence[float] = DEFAULT_LRS,
    epochs: int = DEFAULT_EPOCHS,
    max_length: int = DEFAULT_MAX_LENGTH,
    batch_size: int | None = None,
    random_state: int = 42,
    use_class_weights: bool = True,
) -> Dict[str, Any]:
    """Fine-tune transformer model(s) and evaluate on the held-out test set."""
    set_all_seeds(random_state)

    train_df = pd.read_csv(os.path.join(processed_dir, "train.csv"))
    val_df = pd.read_csv(os.path.join(processed_dir, "val.csv"))
    test_df = pd.read_csv(os.path.join(processed_dir, "test.csv"))

    text_col = "text_clean" if "text_clean" in train_df.columns else "text"
    label_col = "emotion"

    labels = sorted(train_df[label_col].astype(str).unique().tolist())
    label2id = {lbl: idx for idx, lbl in enumerate(labels)}
    id2label = {idx: lbl for idx, lbl in enumerate(labels)}

    tokenizer, model_name = _load_tokenizer_and_model_name(model_names)
    train_ds = _prepare_hf_dataset(train_df, tokenizer, label2id, text_col, label_col, max_length)
    val_ds = _prepare_hf_dataset(val_df, tokenizer, label2id, text_col, label_col, max_length)
    test_ds = _prepare_hf_dataset(test_df, tokenizer, label2id, text_col, label_col, max_length)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    has_gpu = torch.cuda.is_available()
    train_bs = batch_size if batch_size is not None else (16 if has_gpu else 8)
    eval_bs = 32 if has_gpu else 16
    use_fp16 = bool(has_gpu)
    logger.info(
        "Device: %s | Model: %s | train_bs=%d | fp16=%s | epochs=%d | LRs=%s | class_weights=%s",
        torch.cuda.get_device_name(0) if has_gpu else "cpu",
        model_name,
        train_bs,
        use_fp16,
        epochs,
        list(learning_rates),
        use_class_weights,
    )

    # Balanced class weights from training distribution
    class_weight_tensor: Optional[torch.Tensor] = None
    if use_class_weights:
        y_train_ids = [label2id[str(lbl)] for lbl in train_df[label_col].astype(str).tolist()]
        class_weights_np = compute_class_weight(
            class_weight="balanced",
            classes=np.arange(len(labels)),
            y=y_train_ids,
        )
        class_weight_tensor = torch.tensor(class_weights_np, dtype=torch.float)
        logger.info("Class weights: %s", {lbl: round(float(w), 3) for lbl, w in zip(labels, class_weights_np)})

    def hf_compute_metrics(eval_pred: Tuple[np.ndarray, np.ndarray]) -> Dict[str, float]:
        logits, label_ids = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": float(accuracy_score(label_ids, preds)),
            "f1_macro": float(f1_score(label_ids, preds, average="macro", zero_division=0)),
        }

    os.makedirs(output_dir, exist_ok=True)
    tmp_root = os.path.join(os.path.dirname(output_dir), "_marbert_sweep_tmp")
    os.makedirs(tmp_root, exist_ok=True)

    best_lr: Optional[float] = None
    best_model_name: Optional[str] = None
    best_val_f1 = -1.0
    sweep_results: Dict[str, Dict[str, float]] = {}
    exp_counter = 12  # continue from EXP-011

    try:
        for m_name in model_names:
            # Reload tokenizer/model for this candidate if different from current
            if m_name != model_name:
                tokenizer = AutoTokenizer.from_pretrained(m_name)
                train_ds = _prepare_hf_dataset(train_df, tokenizer, label2id, text_col, label_col, max_length)
                val_ds = _prepare_hf_dataset(val_df, tokenizer, label2id, text_col, label_col, max_length)
                test_ds = _prepare_hf_dataset(test_df, tokenizer, label2id, text_col, label_col, max_length)
                data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

            for lr in learning_rates:
                set_all_seeds(random_state)
                run_dir = os.path.join(tmp_root, f"{m_name.replace('/', '_')}_lr_{lr:.0e}")
                if os.path.exists(run_dir):
                    shutil.rmtree(run_dir)

                try:
                    model = AutoModelForSequenceClassification.from_pretrained(
                        m_name,
                        num_labels=len(labels),
                        id2label=id2label,
                        label2id=label2id,
                    )
                except Exception as exc:
                    logger.warning("Model load failed for %s (%s)", m_name, exc)
                    continue

                training_args = TrainingArguments(
                    output_dir=run_dir,
                    eval_strategy="epoch",
                    save_strategy="epoch",
                    save_total_limit=1,
                    load_best_model_at_end=True,
                    metric_for_best_model="f1_macro",
                    greater_is_better=True,
                    learning_rate=lr,
                    per_device_train_batch_size=train_bs,
                    per_device_eval_batch_size=eval_bs,
                    num_train_epochs=epochs,
                    weight_decay=0.01,
                    warmup_ratio=0.1,
                    fp16=use_fp16,
                    logging_strategy="epoch",
                    report_to="none",
                    seed=random_state,
                    data_seed=random_state,
                )

                trainer = WeightedLossTrainer(
                    class_weights=class_weight_tensor,
                    model=model,
                    args=training_args,
                    train_dataset=train_ds,
                    eval_dataset=val_ds,
                    processing_class=tokenizer,
                    data_collator=data_collator,
                    compute_metrics=hf_compute_metrics,
                )
                trainer.train()
                val_eval = trainer.evaluate(val_ds)
                val_f1 = float(val_eval["eval_f1_macro"])
                val_acc = float(val_eval["eval_accuracy"])
                key = f"{m_name}::lr={lr:.0e}"
                sweep_results[key] = {
                    "val_macro_f1": round(val_f1, 4),
                    "val_accuracy": round(val_acc, 4),
                }
                logger.info("%s | Val Accuracy=%.4f | Val Macro F1=%.4f", key, val_acc, val_f1)

                # Log each run to experiment log
                exp_id = f"EXP-{exp_counter:03d}"
                exp_counter += 1
                short_name = "MARBERTv2" if "MARBERT" in m_name else "DarijaBERT"
                _upsert_experiment_log(
                    exp_log_path,
                    {
                        "exp_id": exp_id,
                        "dataset_version": "dz_emotion_v1_clean_2800",
                        "features": f"raw_text_subword_max128 ({m_name})",
                        "model": short_name,
                        "hyperparameters": f"lr={lr:.0e}, epochs={epochs}, batch_size={train_bs}, max_length={max_length}, fp16={use_fp16}, class_weight=balanced",
                        "val_macro_f1": round(val_f1, 4),
                        "accuracy": 0.0,
                        "macro_f1": round(val_f1, 4),
                        "per_class_f1": "{}",
                        "random_seed": random_state,
                        "notes": f"Phase 4 fine-tuned {m_name} with balanced class weights (val only)",
                    },
                )

                if val_f1 > best_val_f1:
                    best_val_f1 = val_f1
                    best_lr = lr
                    best_model_name = m_name
                    trainer.save_model(output_dir)
                    tokenizer.save_pretrained(output_dir)

                del trainer, model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    finally:
        if os.path.exists(tmp_root):
            shutil.rmtree(tmp_root, ignore_errors=True)

    # Reload best saved checkpoint and evaluate on val & held-out test set
    assert best_model_name is not None and best_lr is not None
    best_tokenizer = AutoTokenizer.from_pretrained(output_dir)
    best_model = AutoModelForSequenceClassification.from_pretrained(output_dir)
    eval_args = TrainingArguments(
        output_dir=output_dir,
        per_device_eval_batch_size=eval_bs,
        fp16=use_fp16,
        report_to="none",
        seed=random_state,
    )
    eval_trainer = WeightedLossTrainer(
        class_weights=None,
        model=best_model,
        args=eval_args,
        processing_class=best_tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=best_tokenizer),
    )

    val_pred_out = eval_trainer.predict(val_ds)
    val_pred_ids = np.argmax(val_pred_out.predictions, axis=-1)
    val_pred_labels = [id2label[int(i)] for i in val_pred_ids]
    val_true_labels = val_df[label_col].astype(str).tolist()
    val_metrics = compute_metrics(val_true_labels, val_pred_labels, labels)

    test_pred_out = eval_trainer.predict(test_ds)
    test_logits = test_pred_out.predictions
    test_probs = torch.softmax(torch.tensor(test_logits), dim=-1).numpy()
    test_pred_ids = np.argmax(test_logits, axis=-1)
    test_pred_labels = [id2label[int(i)] for i in test_pred_ids]
    test_true_labels = test_df[label_col].astype(str).tolist()
    test_metrics = compute_metrics(test_true_labels, test_pred_labels, labels)

    short_name = "MARBERTv2" if "MARBERT" in best_model_name else "DarijaBERT"
    logger.info(
        "Best %s (%s, lr=%.0e) | Val Macro F1=%.4f | Test Accuracy=%.4f | Test Macro F1=%.4f",
        best_model_name,
        short_name,
        best_lr,
        val_metrics["macro_f1"],
        test_metrics["accuracy"],
        test_metrics["macro_f1"],
    )
    logger.info("Per-class Test F1: %s", {k: round(v, 4) for k, v in test_metrics["per_class_f1"].items()})
    logger.info("\n%s", generate_classification_report(test_true_labels, test_pred_labels, labels))

    # Save test predictions and evaluation summary under models/marbertv2_best/
    pred_df = pd.DataFrame({
        "id": test_df["id"] if "id" in test_df.columns else np.arange(len(test_df)),
        "text_clean": test_df[text_col].fillna("").astype(str),
        "true_emotion": test_true_labels,
        "pred_emotion": test_pred_labels,
        "confidence": np.max(test_probs, axis=1).round(4),
    })
    for idx, lbl in enumerate(labels):
        pred_df[f"prob_{lbl}"] = test_probs[:, idx].round(4)
    pred_df.to_csv(os.path.join(output_dir, "test_predictions.csv"), index=False, encoding="utf-8")

    eval_summary = {
        "model_name": best_model_name,
        "short_name": short_name,
        "best_learning_rate": best_lr,
        "epochs": epochs,
        "max_length": max_length,
        "batch_size": train_bs,
        "fp16": use_fp16,
        "use_class_weights": use_class_weights,
        "random_seed": random_state,
        "sweep_results": sweep_results,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "labels": labels,
    }
    with open(os.path.join(output_dir, "eval_results.json"), "w", encoding="utf-8") as f:
        json.dump(eval_summary, f, indent=2, ensure_ascii=False)

    # Final experiment log entry for the selected best model (test-evaluated)
    _upsert_experiment_log(
        exp_log_path,
        {
            "exp_id": "EXP-012",
            "dataset_version": "dz_emotion_v1_clean_2800",
            "features": f"raw_text_subword_max128 ({best_model_name})",
            "model": short_name,
            "hyperparameters": f"lr={best_lr:.0e}, epochs={epochs}, batch_size={train_bs}, max_length={max_length}, fp16={use_fp16}, class_weight=balanced",
            "val_macro_f1": round(val_metrics["macro_f1"], 4),
            "accuracy": round(test_metrics["accuracy"], 4),
            "macro_f1": round(test_metrics["macro_f1"], 4),
            "per_class_f1": json.dumps({k: round(v, 4) for k, v in test_metrics["per_class_f1"].items()}),
            "random_seed": random_state,
            "notes": f"Phase 4 best fine-tuned {best_model_name} ({short_name}); class-weighted loss + LR sweep {list(learning_rates)}",
        },
    )
    return eval_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune MARBERTv2/DarijaBERT for Darija emotion detection.")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--output-dir", default="models/marbertv2_best")
    parser.add_argument("--exp-log-path", default="docs/experiments/experiment_log.csv")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-class-weights", action="store_true", help="Disable balanced class weighting")
    args = parser.parse_args()

    finetune_transformer(
        processed_dir=args.processed_dir,
        output_dir=args.output_dir,
        exp_log_path=args.exp_log_path,
        epochs=args.epochs,
        max_length=args.max_length,
        batch_size=args.batch_size,
        random_state=args.seed,
        use_class_weights=not args.no_class_weights,
    )


if __name__ == "__main__":
    main()
