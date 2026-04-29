# train_xlmroberta_classifier.py

import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from features_multilingual import NUM_COLS


class ManipulationDataset(Dataset):
    def __init__(self, texts, numeric, labels, tokenizer, max_length):
        self.texts = list(texts)
        self.numeric = numeric.astype(np.float32)
        self.labels = labels.astype(np.float32)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            str(self.texts[idx]),
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )

        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["numeric_features"] = torch.tensor(self.numeric[idx], dtype=torch.float32)
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.float32)

        return item


class XLMRobertaNumericClassifier(nn.Module):
    def __init__(self, model_name_or_path, num_numeric_features, dropout=0.20):
        super().__init__()

        self.text_encoder = AutoModel.from_pretrained(model_name_or_path)
        hidden = self.text_encoder.config.hidden_size

        self.numeric_mlp = nn.Sequential(
            nn.Linear(num_numeric_features, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
        )

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden + 32, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, input_ids, attention_mask, numeric_features, token_type_ids=None):
        kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }

        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids

        out = self.text_encoder(**kwargs)
        cls = out.last_hidden_state[:, 0, :]
        num = self.numeric_mlp(numeric_features)

        x = torch.cat([cls, num], dim=1)
        logit = self.classifier(x).squeeze(-1)

        return logit


def set_encoder_trainable(model, trainable):
    for p in model.text_encoder.parameters():
        p.requires_grad = trainable


def unfreeze_last_layers(model, last_n_layers):
    set_encoder_trainable(model, False)

    if last_n_layers <= 0:
        return

    encoder = getattr(model.text_encoder, "encoder", None)

    if encoder is not None and hasattr(encoder, "layer"):
        for layer in encoder.layer[-last_n_layers:]:
            for p in layer.parameters():
                p.requires_grad = True


def batch_to_device(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


def evaluate(model, loader, device):
    model.eval()

    all_logits = []
    all_labels = []

    with torch.no_grad():
        for batch in loader:
            batch = batch_to_device(batch, device)
            labels = batch.pop("labels")
            logits = model(**batch)

            all_logits.extend(logits.detach().cpu().numpy().tolist())
            all_labels.extend(labels.detach().cpu().numpy().tolist())

    logits = np.array(all_logits, dtype=np.float32)
    labels = np.array(all_labels, dtype=np.int32)

    probs = 1.0 / (1.0 + np.exp(-logits))
    preds = (probs >= 0.5).astype(np.int32)

    metrics = {
        "accuracy": float(accuracy_score(labels, preds)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
    }

    try:
        metrics["auc"] = float(roc_auc_score(labels, probs))
    except Exception:
        metrics["auc"] = None

    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_path", default="pseudo_train.parquet")
    parser.add_argument("--model_name", default="xlm-roberta-base")
    parser.add_argument("--output_dir", default="xlmroberta_manipulation_model")
    parser.add_argument("--max_length", type=int, default=192)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--valid_size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--freeze_first_epoch", action="store_true")
    parser.add_argument("--last_n_layers", type=int, default=4)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if not os.path.exists(args.train_path):
        raise FileNotFoundError(
            f"{args.train_path} bulunamadı. Önce create_pseudo_labels.py çalıştır."
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Pseudo-labeled veri okunuyor...")
    df = pd.read_parquet(args.train_path)
    df = df[df["weak_label"].isin([0, 1])].copy()

    df["combined_text"] = df["combined_text"].fillna(df["original_text"].fillna("")).astype(str)

    for col in NUM_COLS:
        if col not in df.columns:
            df[col] = 0.0

        df[col] = (
            pd.to_numeric(df[col], errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
        )

    print(df["weak_label"].value_counts())

    train_df, valid_df = train_test_split(
        df,
        test_size=args.valid_size,
        random_state=args.seed,
        stratify=df["weak_label"],
    )

    scaler = StandardScaler()
    X_train_num = scaler.fit_transform(train_df[NUM_COLS].values).astype(np.float32)
    X_valid_num = scaler.transform(valid_df[NUM_COLS].values).astype(np.float32)

    joblib.dump(scaler, output_dir / "numeric_scaler.pkl")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    train_ds = ManipulationDataset(
        train_df["combined_text"].values,
        X_train_num,
        train_df["weak_label"].values,
        tokenizer,
        args.max_length,
    )

    valid_ds = ManipulationDataset(
        valid_df["combined_text"].values,
        X_valid_num,
        valid_df["weak_label"].values,
        tokenizer,
        args.max_length,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )

    valid_loader = DataLoader(
        valid_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = XLMRobertaNumericClassifier(args.model_name, len(NUM_COLS)).to(device)

    if args.freeze_first_epoch:
        print("İlk epoch text encoder frozen.")
        set_encoder_trainable(model, False)
    else:
        unfreeze_last_layers(model, args.last_n_layers)

    pos = float((train_df["weak_label"] == 1).sum())
    neg = float((train_df["weak_label"] == 0).sum())
    pos_weight_value = neg / max(pos, 1.0)

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight_value], device=device)
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    total_steps = max(len(train_loader) * args.epochs, 1)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(total_steps // 10, 1),
        num_training_steps=total_steps,
    )

    best_f1 = -1.0
    best_metrics = None

    for epoch in range(args.epochs):
        if epoch == 1 and args.freeze_first_epoch:
            print("Son encoder layerları açılıyor...")
            unfreeze_last_layers(model, args.last_n_layers)

            optimizer = torch.optim.AdamW(
                [p for p in model.parameters() if p.requires_grad],
                lr=args.lr,
                weight_decay=args.weight_decay,
            )

            scheduler = get_linear_schedule_with_warmup(
                optimizer,
                num_warmup_steps=max(total_steps // 10, 1),
                num_training_steps=total_steps,
            )

        model.train()
        losses = []

        for step, batch in enumerate(train_loader, start=1):
            batch = batch_to_device(batch, device)
            labels = batch.pop("labels")

            optimizer.zero_grad(set_to_none=True)

            logits = model(**batch)
            loss = criterion(logits, labels)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            optimizer.step()
            scheduler.step()

            losses.append(float(loss.item()))

            if step % 100 == 0:
                print(
                    f"Epoch {epoch + 1}/{args.epochs} "
                    f"step {step}/{len(train_loader)} "
                    f"loss={np.mean(losses[-100:]):.4f}"
                )

        metrics = evaluate(model, valid_loader, device)
        metrics["train_loss"] = float(np.mean(losses)) if losses else None

        print(f"Epoch {epoch + 1} metrics:")
        print(json.dumps(metrics, indent=2))

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_metrics = metrics

            print("En iyi model kaydediliyor...")

            tokenizer.save_pretrained(output_dir / "tokenizer")
            model.text_encoder.save_pretrained(output_dir / "text_encoder")
            torch.save(model.state_dict(), output_dir / "model_state.pt")

    config = {
        "model_name": args.model_name,
        "max_length": args.max_length,
        "num_numeric_features": len(NUM_COLS),
        "numeric_cols": NUM_COLS,
        "threshold": 0.5,
        "best_metrics": best_metrics,
    }

    with open(output_dir / "classifier_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    print("Bitti.")
    print(f"Model klasörü: {output_dir}")
    print("Best metrics:")
    print(json.dumps(best_metrics, indent=2))


if __name__ == "__main__":
    main()