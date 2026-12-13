"""Fine-tune Algerian Darija emotion transformers with Focal Loss + Label Smoothing.

Phase 4 (revised): DziriBERT fine-tuning.
Phase 6: Transformer Stacking Ensemble (OOF probabilities + meta-learner).

Dialectal Arabic fine-tuning performs better without lemmatization/stemming
(empirical finding on Darija / Algerian dialect).

Backbones supported:
- alger-ia/dziribert (primary, Algerian pretrained)
- UBC-NLP/MARBERTv2 (previous run ~71%)
- aubmindlab/bert-base-arabertv2 (fallback)

Features:
- Focal Loss (gamma=2) + Label Smoothing (smoothing=0.1) via custom Trainer
- Learning-rate tuning over {2e-5, 3e-5, 5e-5} on validation split
- Out-of-fold (OOF) predict_proba on train set via 5-fold StratifiedKFold CV
- Test-set predict_proba for each model
- Saves best checkpoint to models/{model_name}_best/

Usage
-----
    # Phase 4: DziriBERT fine-tuning + OOF probs
    python -m src.mining.finetune_transformer --model_name alger-ia/dziribert --output_dir models/dziribert_best

    # Phase 6: MARBERTv2 + AraBERTv2 fine-tuning + OOF probs (for stacking)
    python -m src.mining.finetune_transformer --model_name UBC-NLP/MARBERTv2 --output_dir models/marbertv2_best
    python -m src.mining.finetune_transformer --model_name aubmindlab/bert-base-arabertv2 --output_dir models/arabertv2_best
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
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from src.config import (
    RANDOM_SEED,
    TRANSFORMER_BATCH_SIZE,
    TRANSFORMER_EPOCHS,
    TRANSFORMER_FOCAL_GAMMA,
    TRANSFORMER_LABEL_SMOOTHING,
    TRANSFORMER_MAX_LENGTH,
)
from src.evaluation.evaluate import compute_metrics, generate_classification_report
from src.mining.losses import FocalLabelSmoothLoss, compute_class_weights

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

DEFAULT_MODELS: Tuple[str, ...] = (
    "alger-ia/dziribert",
    "UBC-NLP/MARBERTv2",
    "aubmindlab/bert-base-arabertv2",
)


def set_all_seeds(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    set_seed(seed)


def _load_tokenizer_and_model_name(
    model_names: Sequence[str],
) -> Tuple[Any, str]:
    last_exc: Optional[Exception] = None
    for candidate in model_names:
        try:
            logger.info("Loading tokenizer for %s...", candidate)
            tokenizer = AutoTokenizer.from_pretrained(candidate)
            return tokenizer, candidate
        except Exception as exc:
            last_exc = exc
            logger.warning("Failed to load %s (%s). Trying next...", candidate, exc)
    raise RuntimeError(f"Could not load any candidate model ({list(model_names)}). Last error: {last_exc}")


def _prepare_hf_dataset(
    df: pd.DataFrame,
    tokenizer: Any,
    label2id: Dict[str, int],
    text_col: str = "text_clean",
    label_col: str = "emotion",
    max_length: int = TRANSFORMER_MAX_LENGTH,
) -> Dataset:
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


class FocalTrainer(Trainer):
    """Trainer with Focal Loss + Label Smoothing compute_loss override."""

    def __init__(self, criterion: Optional[nn.Module] = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.criterion = criterion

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
        if self.criterion is not None and labels is not None:
            loss = self.criterion(logits, labels)
        else:
            loss = outputs.loss
        return (loss, outputs) if return_outputs else loss


def finetune_transformer(
    processed_dir: str = "data/processed",
    output_dir: str = "models/dziribert_best",
    exp_log_path: str = "docs/experiments/experiment_log.csv",
    model_names: Sequence[str] = DEFAULT_MODELS,
    learning_rates: Sequence[float] = (2e-5, 3e-5, 5e-5),
    epochs: int = TRANSFORMER_EPOCHS,
    max_length: int = TRANSFORMER_MAX_LENGTH,
    batch_size: int | None = None,
    random_state: int = RANDOM_SEED,
    use_class_weights: bool = True,
    extract_oof: bool = True,
    n_folds: int = 5,
) -> Dict[str, Any]:
    """Fine-tune transformer model(s), tune LR, extract OOF/test probas, and evaluate."""
    set_all_seeds(random_state)

    train_df = pd.read_csv(os.path.join(processed_dir, "train.csv"))
    val_df = pd.read_csv(os.path.join(processed_dir, "val.csv"))
    test_df = pd.read_csv(os.path.join(processed_dir, "test.csv"))

    text_col = "text_clean" if "text_clean" in train_df.columns else "text"
    label_col = "emotion"

    labels = sorted(train_df[label_col].astype(str).unique().tolist())
    label2id = {lbl: idx for idx, lbl in enumerate(labels)}
    id2label = {idx: lbl for idx, lbl in enumerate(labels)}
    num_classes = len(labels)

    has_gpu = torch.cuda.is_available()
    train_bs = batch_size if batch_size is not None else (16 if has_gpu else 8)
    eval_bs = 32 if has_gpu else 16
    use_fp16 = bool(has_gpu)
    logger.info(
        "Device: %s | batch_size=%d | fp16=%s | epochs=%d | LRs=%s | n_folds=%d",
        torch.cuda.get_device_name(0) if has_gpu else "cpu",
        train_bs,
        use_fp16,
        epochs,
        list(learning_rates),
        n_folds,
    )

    # Class weights (balanced)
    class_weight_tensor: Optional[torch.Tensor] = None
    if use_class_weights:
        y_train_ids = [label2id[str(lbl)] for lbl in train_df[label_col].astype(str).tolist()]
        cw = compute_class_weights(y_train_ids, num_classes)
        if cw is not None:
            class_weight_tensor = cw
            logger.info(
                "Class weights: %s",
                {lbl: round(float(w), 3) for lbl, w in zip(labels, class_weight_tensor.tolist())},
            )

    criterion = FocalLabelSmoothLoss(
        gamma=TRANSFORMER_FOCAL_GAMMA,
        alpha=class_weight_tensor,
        smoothing=TRANSFORMER_LABEL_SMOOTHING,
    )

    os.makedirs(output_dir, exist_ok=True)
    tmp_root = os.path.join(os.path.dirname(output_dir), "_ft_sweep_tmp")
    os.makedirs(tmp_root, exist_ok=True)

    all_results: Dict[str, Dict[str, Any]] = {}
    exp_counter = 16  # continue from EXP-015

    try:
        for m_name in model_names:
            logger.info("=" * 60)
            logger.info("Fine-tuning %s", m_name)
            logger.info("=" * 60)

            try:
                tokenizer = AutoTokenizer.from_pretrained(m_name)
            except Exception as exc:
                logger.warning("Tokenizer load failed for %s (%s); skipping", m_name, exc)
                continue

            train_ds = _prepare_hf_dataset(train_df, tokenizer, label2id, text_col, label_col, max_length)
            val_ds = _prepare_hf_dataset(val_df, tokenizer, label2id, text_col, label_col, max_length)
            test_ds = _prepare_hf_dataset(test_df, tokenizer, label2id, text_col, label_col, max_length)
            data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

            def hf_compute_metrics(eval_pred: Tuple[np.ndarray, np.ndarray]) -> Dict[str, float]:
                logits, label_ids = eval_pred
                preds = np.argmax(logits, axis=-1)
                return {
                    "accuracy": float(accuracy_score(label_ids, preds)),
                    "f1_macro": float(f1_score(label_ids, preds, average="macro", zero_division=0)),
                }

            best_lr: Optional[float] = None
            best_val_f1 = -1.0
            lr_results: Dict[str, Dict[str, float]] = {}
            best_model_state: Optional[Dict[str, torch.Tensor]] = None

            for lr in learning_rates:
                set_all_seeds(random_state)
                run_dir = os.path.join(tmp_root, f"{m_name.replace('/', '_')}_lr_{lr:.0e}")
                if os.path.exists(run_dir):
                    shutil.rmtree(run_dir)

                try:
                    model = AutoModelForSequenceClassification.from_pretrained(
                        m_name,
                        num_labels=num_classes,
                        id2label=id2label,
                        label2id=label2id,
                    )
                except Exception as exc:
                    logger.warning("Model load failed for %s (%s)", m_name, exc)
                    break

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

                trainer = FocalTrainer(
                    criterion=criterion,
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
                lr_results[f"{lr:.0e}"] = {"val_macro_f1": round(val_f1, 4), "val_accuracy": round(val_acc, 4)}
                logger.info("%s | lr=%.0e | Val Acc=%.4f | Val Macro F1=%.4f", m_name, lr, val_acc, val_f1)

                # Log each run to experiment log
                exp_id = f"EXP-{exp_counter:03d}"
                exp_counter += 1
                short_name = m_name.split("/")[-1]
                _upsert_experiment_log(
                    exp_log_path,
                    {
                        "exp_id": exp_id,
                        "dataset_version": "dz_emotion_v1_clean_2800",
                        "features": f"raw_text_subword_max128 ({m_name})",
                        "model": short_name,
                        "hyperparameters": f"lr={lr:.0e}, epochs={epochs}, batch_size={train_bs}, max_length={max_length}, fp16={use_fp16}, focal_loss=True, label_smoothing={TRANSFORMER_LABEL_SMOOTHING}",
                        "val_macro_f1": round(val_f1, 4),
                        "accuracy": 0.0,
                        "macro_f1": round(val_f1, 4),
                        "per_class_f1": "{}",
                        "random_seed": random_state,
                        "notes": f"Phase 4 fine-tuned {m_name} with Focal Loss + Label Smoothing (val only)",
                    },
                )

                if val_f1 > best_val_f1:
                    best_val_f1 = val_f1
                    best_lr = lr
                    best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

                del trainer, model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            # ---- Save best model for this backbone ----
            if best_model_state is not None and best_lr is not None:
                # Reconstruct model and load best state
                best_model = AutoModelForSequenceClassification.from_pretrained(
                    m_name,
                    num_labels=num_classes,
                    id2label=id2label,
                    label2id=label2id,
                )
                best_model.load_state_dict(best_model_state)
                best_model.save_pretrained(output_dir)
                tokenizer.save_pretrained(output_dir)
                logger.info("Saved best %s checkpoint to %s (lr=%.0e, val_f1=%.4f)", m_name, output_dir, best_lr, best_val_f1)

                # ---- Extract OOF probabilities via 5-fold CV on train ----
                oof_proba: Optional[np.ndarray] = None
                if extract_oof:
                    logger.info("Extracting OOF probabilities for %s (5-fold CV)...", m_name)
                    oof_proba = np.zeros((len(train_df), num_classes), dtype=np.float32)
                    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
                    y_train_ids_np = np.array([label2id[str(lbl)] for lbl in train_df[label_col].astype(str).tolist()])

                    for fold, (train_idx, val_idx) in enumerate(skf.split(train_df, y_train_ids_np)):
                        set_all_seeds(random_state)
                        fold_model = AutoModelForSequenceClassification.from_pretrained(
                            m_name,
                            num_labels=num_classes,
                            id2label=id2label,
                            label2id=label2id,
                        )
                        fold_ds_train = _prepare_hf_dataset(
                            train_df.iloc[train_idx], tokenizer, label2id, text_col, label_col, max_length
                        )
                        fold_ds_val = _prepare_hf_dataset(
                            train_df.iloc[val_idx], tokenizer, label2id, text_col, label_col, max_length
                        )

                        fold_args = TrainingArguments(
                            output_dir=os.path.join(tmp_root, f"oof_{m_name.replace('/', '_')}_fold{fold}"),
                            eval_strategy="no",
                            save_strategy="no",
                            learning_rate=best_lr,
                            per_device_train_batch_size=train_bs,
                            per_device_eval_batch_size=eval_bs,
                            num_train_epochs=epochs,
                            weight_decay=0.01,
                            warmup_ratio=0.1,
                            fp16=use_fp16,
                            report_to="none",
                            seed=random_state,
                            data_seed=random_state,
                        )
                        fold_trainer = FocalTrainer(
                            criterion=criterion,
                            model=fold_model,
                            args=fold_args,
                            train_dataset=fold_ds_train,
                            eval_dataset=fold_ds_val,
                            processing_class=tokenizer,
                            data_collator=data_collator,
                            compute_metrics=hf_compute_metrics,
                        )
                        fold_trainer.train()

                        # Predict probas on fold validation portion
                        fold_pred = fold_trainer.predict(fold_ds_val)
                        fold_logits = fold_pred.predictions
                        fold_probs = torch.softmax(torch.tensor(fold_logits), dim=-1).numpy()
                        oof_proba[val_idx] = fold_probs

                        del fold_trainer, fold_model
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

                    np.save(os.path.join(output_dir, "oof_proba.npy"), oof_proba)
                    logger.info("Saved OOF probabilities to %s/oof_proba.npy shape=%s", output_dir, oof_proba.shape)

                # ---- Test-set probabilities ----
                eval_args = TrainingArguments(
                    output_dir=output_dir,
                    per_device_eval_batch_size=eval_bs,
                    fp16=use_fp16,
                    report_to="none",
                    seed=random_state,
                )
                eval_trainer = FocalTrainer(
                    criterion=None,
                    model=best_model,
                    args=eval_args,
                    processing_class=tokenizer,
                    data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
                    compute_metrics=hf_compute_metrics,
                )
                test_pred_out = eval_trainer.predict(test_ds)
                test_logits = test_pred_out.predictions
                test_probs = torch.softmax(torch.tensor(test_logits), dim=-1).numpy()
                test_pred_ids = np.argmax(test_logits, axis=-1)
                test_pred_labels = [id2label[int(i)] for i in test_pred_ids]
                test_true_labels = test_df[label_col].astype(str).tolist()
                test_metrics = compute_metrics(test_true_labels, test_pred_labels, labels)

                np.save(os.path.join(output_dir, "test_proba.npy"), test_probs)
                logger.info("Saved test probabilities to %s/test_proba.npy shape=%s", output_dir, test_probs.shape)

                # ---- Validation metrics (reload best) ----
                val_pred_out = eval_trainer.predict(val_ds)
                val_pred_ids = np.argmax(val_pred_out.predictions, axis=-1)
                val_pred_labels = [id2label[int(i)] for i in val_pred_ids]
                val_true_labels = val_df[label_col].astype(str).tolist()
                val_metrics = compute_metrics(val_true_labels, val_pred_labels, labels)

                short_name = m_name.split("/")[-1]
                logger.info(
                    "Best %s (lr=%.0e) | Val Macro F1=%.4f | Test Accuracy=%.4f | Test Macro F1=%.4f",
                    m_name, best_lr, val_metrics["macro_f1"], test_metrics["accuracy"], test_metrics["macro_f1"],
                )
                logger.info("Per-class Test F1: %s", {k: round(v, 4) for k, v in test_metrics["per_class_f1"].items()})
                logger.info("\n%s", generate_classification_report(test_true_labels, test_pred_labels, labels))

                # Save predictions CSV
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

                # Save eval results JSON
                eval_summary = {
                    "model_name": m_name,
                    "short_name": short_name,
                    "best_learning_rate": best_lr,
                    "epochs": epochs,
                    "max_length": max_length,
                    "batch_size": train_bs,
                    "fp16": use_fp16,
                    "use_class_weights": use_class_weights,
                    "focal_gamma": TRANSFORMER_FOCAL_GAMMA,
                    "label_smoothing": TRANSFORMER_LABEL_SMOOTHING,
                    "random_seed": random_state,
                    "lr_sweep_results": lr_results,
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
                        "exp_id": f"EXP-{exp_counter:03d}",
                        "dataset_version": "dz_emotion_v1_clean_2800",
                        "features": f"raw_text_subword_max128 ({m_name})",
                        "model": short_name,
                        "hyperparameters": f"lr={best_lr:.0e}, epochs={epochs}, batch_size={train_bs}, max_length={max_length}, fp16={use_fp16}, focal_loss=True, label_smoothing={TRANSFORMER_LABEL_SMOOTHING}",
                        "val_macro_f1": round(val_metrics["macro_f1"], 4),
                        "accuracy": round(test_metrics["accuracy"], 4),
                        "macro_f1": round(test_metrics["macro_f1"], 4),
                        "per_class_f1": json.dumps({k: round(v, 4) for k, v in test_metrics["per_class_f1"].items()}),
                        "random_seed": random_state,
                        "notes": f"Phase 4 best fine-tuned {m_name} ({short_name}); Focal Loss + Label Smoothing + LR sweep {list(lr_results.keys())}",
                    },
                )
                exp_counter += 1

                all_results[m_name] = {
                    "short_name": short_name,
                    "best_lr": best_lr,
                    "val_metrics": val_metrics,
                    "test_metrics": test_metrics,
                    "eval_summary": eval_summary,
                }

                del best_model, eval_trainer
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    finally:
        if os.path.exists(tmp_root):
            shutil.rmtree(tmp_root, ignore_errors=True)

    return all_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Algerian Darija emotion transformers.")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--output-dir", default="models/dziribert_best")
    parser.add_argument("--exp-log-path", default="docs/experiments/experiment_log.csv")
    parser.add_argument("--model-name", type=str, default=None, help="Single model to fine-tune (overrides default list)")
    parser.add_argument("--models", type=str, default=None, help="Comma-separated list of model names")
    parser.add_argument("--epochs", type=int, default=TRANSFORMER_EPOCHS)
    parser.add_argument("--max-length", type=int, default=TRANSFORMER_MAX_LENGTH)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--no-class-weights", action="store_true", help="Disable balanced class weighting")
    parser.add_argument("--no-oof", action="store_true", help="Disable OOF probability extraction")
    args = parser.parse_args()

    if args.model_name:
        model_names = (args.model_name,)
    elif args.models:
        model_names = tuple(s.strip() for s in args.models.split(","))
    else:
        model_names = DEFAULT_MODELS

    finetune_transformer(
        processed_dir=args.processed_dir,
        output_dir=args.output_dir,
        exp_log_path=args.exp_log_path,
        model_names=model_names,
        epochs=args.epochs,
        max_length=args.max_length,
        batch_size=args.batch_size,
        random_state=args.seed,
        use_class_weights=not args.no_class_weights,
        extract_oof=not args.no_oof,
    )


if __name__ == "__main__":
    main()
