#!/usr/bin/env python3
"""Fast offline local laptop training script (Apple Silicon MPS / CPU).

Trains a lightweight PyTorch classification head over locally cached
all-MiniLM-L6-v2 embeddings using data/processed/{train,val,test}.csv
with zero network/model downloads.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from transformers import AutoModel, AutoTokenizer

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = REPO_ROOT / "data" / "processed"
MODELS_DIR = REPO_ROOT / "models"
EXPORTS_DIR = REPO_ROOT / "data" / "exports"


class LocalDoomHead(nn.Module):
    def __init__(self, in_dim: int = 384, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def encode_texts(texts: list[str], tok, enc, batch_size: int = 32) -> torch.Tensor:
    embs = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            inp = tok(batch, padding=True, truncation=True, max_length=128, return_tensors="pt")
            out = enc(**inp).last_hidden_state.mean(dim=1)
            out = torch.nn.functional.normalize(out, p=2, dim=1)
            embs.append(out.cpu())
    return torch.cat(embs, dim=0)


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    model_id = "sentence-transformers/all-MiniLM-L6-v2"
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    enc = AutoModel.from_pretrained(model_id, local_files_only=True).eval()

    x_train = encode_texts(train_df["text"].fillna("").astype(str).tolist(), tok, enc).to(device)
    y_train = torch.tensor(train_df["label"].astype(int).values, dtype=torch.long, device=device)

    x_val = encode_texts(val_df["text"].fillna("").astype(str).tolist(), tok, enc).to(device)
    y_val = torch.tensor(val_df["label"].astype(int).values, dtype=torch.long, device=device)

    x_test = encode_texts(test_df["text"].fillna("").astype(str).tolist(), tok, enc).to(device)
    y_test = test_df["label"].astype(int).values

    clf = LocalDoomHead(in_dim=x_train.shape[1]).to(device)
    opt = torch.optim.AdamW(clf.parameters(), lr=2e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    history = []
    best_val_acc = 0.0
    best_state = None
    for epoch in range(1, 16):
        clf.train()
        opt.zero_grad()
        logits = clf(x_train)
        loss = crit(logits, y_train)
        loss.backward()
        opt.step()

        clf.eval()
        with torch.no_grad():
            val_logits = clf(x_val)
            val_loss = crit(val_logits, y_val).item()
            val_preds = val_logits.argmax(dim=-1)
            val_acc = float((val_preds == y_val).float().mean().item())
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu() for k, v in clf.state_dict().items()}
        history.append({"epoch": epoch, "train_loss": round(loss.item(), 4), "val_loss": round(val_loss, 4), "val_acc": round(val_acc, 4)})

    if best_state is not None:
        clf.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    clf.eval()
    with torch.no_grad():
        test_probs = torch.softmax(clf(x_test), dim=-1)[:, 1].cpu().numpy()
    test_preds = (test_probs >= 0.5).astype(int)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = MODELS_DIR / "doom_classifier_local.pt"
    torch.save({"state_dict": best_state or clf.state_dict(), "encoder": model_id, "device_trained": str(device)}, ckpt_path)

    metrics = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "encoder": model_id,
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "test_rows": len(test_df),
        "test_accuracy": round(float(accuracy_score(y_test, test_preds)), 4),
        "test_f1": round(float(f1_score(y_test, test_preds, zero_division=0)), 4),
        "test_auroc": round(float(roc_auc_score(y_test, test_probs)), 4),
        "best_val_acc": round(best_val_acc, 4),
        "checkpoint": str(ckpt_path.relative_to(REPO_ROOT)),
        "final_epoch": history[-1],
    }
    with open(EXPORTS_DIR / "local_train_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
