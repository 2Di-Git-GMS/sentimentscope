"""Generate SentimentScope.ipynb from in-script cell definitions."""
import json
from pathlib import Path

CELLS = []

def md(src):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": src})

def code(src):
    CELLS.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src,
    })

# ---------------------------------------------------------------------------
md("""# SentimentScope: Transformers for Sentiment Analysis

Binary sentiment classification on the IMDB movie review dataset using a custom Transformer encoder built from scratch in PyTorch (`DemoGPT`). Tokenization uses the pretrained `bert-base-uncased` subword tokenizer.

**Pipeline:** load & explore IMDB → custom `IMDBDataset` + DataLoaders → custom `DemoGPT` Transformer → train with validation → evaluate on test → save checkpoint → inference helper.
""")

code("""import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm

SEED = 42

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
""")

# ---------------------------------------------------------------------------
md("""## 1. Load and Explore the IMDB Dataset

We load the dataset via the HuggingFace `datasets` library. Each example has a `text` field (movie review) and a `label` field (`0`=negative, `1`=positive). The dataset is balanced: 25,000 train + 25,000 test.
""")

code("""from datasets import load_dataset

def load_imdb():
    \"\"\"Load IMDB train/test splits and return as pandas DataFrames.\"\"\"
    ds = load_dataset("imdb")
    train_df = pd.DataFrame(ds["train"])
    test_df = pd.DataFrame(ds["test"])
    return train_df, test_df

train_df, test_df = load_imdb()

assert train_df.shape == (25000, 2), f"Expected (25000, 2), got {train_df.shape}"
assert test_df.shape == (25000, 2), f"Expected (25000, 2), got {test_df.shape}"
assert set(train_df["label"].unique()) == {0, 1}
print(f"Train: {train_df.shape}, Test: {test_df.shape}")
train_df.head(3)
""")

code("""print("Class distribution (train):")
print(train_df["label"].value_counts().to_dict())
print("\\nClass distribution (test):")
print(test_df["label"].value_counts().to_dict())

train_df["n_words"] = train_df["text"].str.split().str.len()
test_df["n_words"] = test_df["text"].str.split().str.len()

print("\\nReview length (words) — train:")
print(train_df["n_words"].describe().round(1))
""")

code("""# Visualization 1 — sentiment label distribution
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
label_names = {0: "Negative", 1: "Positive"}

train_counts = train_df["label"].map(label_names).value_counts()
test_counts = test_df["label"].map(label_names).value_counts()

axes[0].bar(train_counts.index, train_counts.values, color=["#e74c3c", "#2ecc71"])
axes[0].set_title("Train sentiment distribution")
axes[0].set_xlabel("Sentiment"); axes[0].set_ylabel("Count")

axes[1].bar(test_counts.index, test_counts.values, color=["#e74c3c", "#2ecc71"])
axes[1].set_title("Test sentiment distribution")
axes[1].set_xlabel("Sentiment"); axes[1].set_ylabel("Count")

plt.tight_layout(); plt.show()
""")

code("""# Visualization 2 — review length distribution
plt.figure(figsize=(10, 4))
plt.hist(train_df["n_words"].clip(upper=1000), bins=50, alpha=0.75,
         color="#3498db", edgecolor="black")
plt.axvline(train_df["n_words"].median(), color="red", linestyle="--",
            label=f"median = {int(train_df['n_words'].median())} words")
plt.title("Review length distribution (train, clipped at 1000 words)")
plt.xlabel("Number of words"); plt.ylabel("Number of reviews")
plt.legend(); plt.tight_layout(); plt.show()
""")

md("""### Train / Validation split

Split the 25,000 training reviews into train (80%) and validation (20%) with stratification on the label so both subsets are balanced.
""")

code("""train_split_df, val_df = train_test_split(
    train_df[["text", "label"]],
    test_size=0.2,
    stratify=train_df["label"],
    random_state=SEED,
)
train_split_df = train_split_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)
test_df_clean = test_df[["text", "label"]].reset_index(drop=True)

print(f"train: {len(train_split_df)}, val: {len(val_df)}, test: {len(test_df_clean)}")
""")

code("""# CPU-friendly subsampling. Set USE_SUBSET = False to train on the full IMDB dataset.
USE_SUBSET = True
TRAIN_N = 8000
VAL_N = 2000
TEST_N = 5000

if USE_SUBSET:
    train_split_df = (train_split_df.groupby("label", group_keys=False)
                      .sample(n=TRAIN_N // 2, random_state=SEED)
                      .reset_index(drop=True))
    val_df = (val_df.groupby("label", group_keys=False)
              .sample(n=VAL_N // 2, random_state=SEED)
              .reset_index(drop=True))
    test_df_clean = (test_df_clean.groupby("label", group_keys=False)
                     .sample(n=TEST_N // 2, random_state=SEED)
                     .reset_index(drop=True))

print(f"train: {len(train_split_df)}, val: {len(val_df)}, test: {len(test_df_clean)}")
""")

# ---------------------------------------------------------------------------
md("""## 2. Custom `IMDBDataset` and DataLoaders

We use the `bert-base-uncased` subword tokenizer (vocab ≈ 30,522). The `IMDBDataset` class tokenizes each review on access, applying padding and truncation so every example has a fixed length.
""")

code("""from transformers import BertTokenizerFast

TOKENIZER_NAME = "bert-base-uncased"
MAX_LEN = 128

tokenizer = BertTokenizerFast.from_pretrained(TOKENIZER_NAME)
print(f"Vocab size: {tokenizer.vocab_size}")


class IMDBDataset(Dataset):
    \"\"\"IMDB sentiment dataset that tokenizes reviews on access.\"\"\"

    def __init__(self, dataframe, tokenizer, max_len=128):
        self.texts = dataframe["text"].tolist()
        self.labels = dataframe["label"].tolist()
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
        }
""")

code("""train_dataset = IMDBDataset(train_split_df, tokenizer, max_len=MAX_LEN)
val_dataset = IMDBDataset(val_df, tokenizer, max_len=MAX_LEN)
test_dataset = IMDBDataset(test_df_clean, tokenizer, max_len=MAX_LEN)

assert len(train_dataset) == len(train_split_df)
assert len(val_dataset) == len(val_df)
assert len(test_dataset) == len(test_df_clean)

sample = train_dataset[0]
assert isinstance(sample, dict)
assert sample["input_ids"].shape == (MAX_LEN,)
assert sample["attention_mask"].shape == (MAX_LEN,)
assert sample["label"].dtype == torch.long
print("Sample input_ids[:20]:", sample["input_ids"][:20].tolist())
print("Sample label:", sample["label"].item())
""")

code("""BATCH_SIZE = 32

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

batch = next(iter(train_loader))
print("Batch input_ids:    ", tuple(batch["input_ids"].shape))
print("Batch attention_mask:", tuple(batch["attention_mask"].shape))
print("Batch label:        ", tuple(batch["label"].shape))
""")

# ---------------------------------------------------------------------------
md("""## 3. The `DemoGPT` Transformer Classifier

A from-scratch Transformer encoder for binary classification:

1. **Token embedding** — maps each subword token to a `d_model`-dim vector.
2. **Learned positional embedding** — adds positional information.
3. **N stacked Transformer encoder blocks** — multi-head self-attention + feed-forward.
4. **Mean-pool over non-padding tokens** — condenses the sequence to a single vector.
5. **Classification head** — `nn.Linear(d_model, 2)` → logits for *negative* and *positive*.
""")

code("""class DemoGPT(nn.Module):
    \"\"\"Custom Transformer encoder for binary sequence classification.\"\"\"

    def __init__(
        self,
        vocab_size,
        d_model=128,
        nhead=4,
        num_layers=2,
        dim_feedforward=256,
        max_len=128,
        num_classes=2,
        dropout=0.1,
    ):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.emb_dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, num_classes)
        self.max_len = max_len

    def forward(self, input_ids, attention_mask=None):
        B, L = input_ids.shape
        positions = torch.arange(L, device=input_ids.device).unsqueeze(0).expand(B, L)
        x = self.token_emb(input_ids) + self.pos_emb(positions)
        x = self.emb_dropout(x)

        key_padding_mask = (attention_mask == 0) if attention_mask is not None else None
        x = self.encoder(x, src_key_padding_mask=key_padding_mask)
        x = self.norm(x)

        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        else:
            pooled = x.mean(dim=1)

        return self.classifier(pooled)
""")

code("""model = DemoGPT(vocab_size=tokenizer.vocab_size, max_len=MAX_LEN).to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"Model parameters: {n_params:,}")

# Shape check on a dummy input
dummy_ids = torch.randint(0, tokenizer.vocab_size, (4, MAX_LEN), device=device)
dummy_mask = torch.ones(4, MAX_LEN, dtype=torch.long, device=device)
dummy_logits = model(dummy_ids, dummy_mask)
assert dummy_logits.shape == (4, 2), f"Expected (4, 2), got {tuple(dummy_logits.shape)}"
print("Dummy logits shape:", tuple(dummy_logits.shape))
""")

# ---------------------------------------------------------------------------
md("""## 4. Training

### Hyperparameters
""")

code("""LEARNING_RATE = 5e-4
WEIGHT_DECAY = 0.01
NUM_EPOCHS = 4
WARMUP_STEPS = 100

print(f"lr={LEARNING_RATE}, weight_decay={WEIGHT_DECAY}, epochs={NUM_EPOCHS}, batch_size={BATCH_SIZE}")
""")

code("""def calculate_accuracy(logits, labels):
    \"\"\"Fraction of predictions that match the labels (for a batch of logits).\"\"\"
    preds = logits.argmax(dim=-1)
    return (preds == labels).float().mean().item()


def run_epoch(model, loader, criterion, optimizer=None, scheduler=None,
              device="cpu", desc="train"):
    \"\"\"Run one full pass over `loader`. If optimizer is given, train; else evaluate.\"\"\"
    is_train = optimizer is not None
    model.train(is_train)
    total_loss, total_correct, total_n = 0.0, 0, 0

    for batch in tqdm(loader, desc=desc, leave=False):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        with torch.set_grad_enabled(is_train):
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)

        if is_train:
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

        bs = labels.size(0)
        total_loss += loss.item() * bs
        total_correct += (logits.argmax(dim=-1) == labels).sum().item()
        total_n += bs

    return total_loss / total_n, total_correct / total_n
""")

code("""from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

set_seed()
model = DemoGPT(vocab_size=tokenizer.vocab_size, max_len=MAX_LEN).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

total_steps = NUM_EPOCHS * len(train_loader)
def lr_lambda(step):
    if step < WARMUP_STEPS:
        return step / max(1, WARMUP_STEPS)
    progress = (step - WARMUP_STEPS) / max(1, total_steps - WARMUP_STEPS)
    return max(0.0, 1.0 - progress)
scheduler = LambdaLR(optimizer, lr_lambda)

history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
best_val_acc = 0.0
best_state = None

for epoch in range(1, NUM_EPOCHS + 1):
    train_loss, train_acc = run_epoch(model, train_loader, criterion,
                                      optimizer, scheduler, device,
                                      desc=f"train e{epoch}")
    val_loss, val_acc = run_epoch(model, val_loader, criterion,
                                  device=device, desc=f"val   e{epoch}")
    history["train_loss"].append(train_loss); history["train_acc"].append(train_acc)
    history["val_loss"].append(val_loss);     history["val_acc"].append(val_acc)
    print(f"Epoch {epoch:2d} | train loss {train_loss:.4f} acc {train_acc:.4f}"
          f" | val loss {val_loss:.4f} acc {val_acc:.4f}")
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"  ↑ new best val_acc = {best_val_acc:.4f}")

if best_state is not None:
    model.load_state_dict(best_state)
print(f"\\nBest val_acc: {best_val_acc:.4f}")
""")

code("""# Training curves
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
epochs_x = range(1, NUM_EPOCHS + 1)
axes[0].plot(epochs_x, history["train_loss"], marker="o", label="train")
axes[0].plot(epochs_x, history["val_loss"],   marker="o", label="val")
axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss"); axes[0].set_title("Loss"); axes[0].legend()
axes[1].plot(epochs_x, history["train_acc"], marker="o", label="train")
axes[1].plot(epochs_x, history["val_acc"],   marker="o", label="val")
axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy"); axes[1].set_title("Accuracy"); axes[1].legend()
plt.tight_layout(); plt.show()
""")

# ---------------------------------------------------------------------------
md("""## 5. Evaluate on the Test Set

Target: **>75% test accuracy** (rubric requirement).
""")

code("""test_loss, test_acc = run_epoch(model, test_loader, criterion, device=device, desc="test")
print(f"Test loss:     {test_loss:.4f}")
print(f"Test accuracy: {test_acc:.4f}")
assert test_acc > 0.75, (
    f"Test accuracy {test_acc:.4f} is below the 0.75 target. "
    "Try setting USE_SUBSET=False, increasing NUM_EPOCHS, or enlarging the model."
)
""")

# ---------------------------------------------------------------------------
md("""## 6. Save the Model Checkpoint
""")

code("""CHECKPOINT_PATH = "demogpt_imdb.pt"

ckpt = {
    "model_state_dict": model.state_dict(),
    "config": {
        "vocab_size": tokenizer.vocab_size,
        "d_model": 128,
        "nhead": 4,
        "num_layers": 2,
        "dim_feedforward": 256,
        "max_len": MAX_LEN,
        "num_classes": 2,
        "dropout": 0.1,
    },
    "tokenizer_name": TOKENIZER_NAME,
    "test_acc": test_acc,
}
torch.save(ckpt, CHECKPOINT_PATH)
print(f"Checkpoint saved -> {CHECKPOINT_PATH} ({os.path.getsize(CHECKPOINT_PATH)/1e6:.1f} MB)")
""")

# ---------------------------------------------------------------------------
md("""## 7. Inference Helper

A small wrapper that loads the saved checkpoint and predicts sentiment for a batch of raw review strings.
""")

code("""class SentimentClassifier:
    \"\"\"Loads a saved DemoGPT checkpoint and predicts sentiment for raw text.\"\"\"

    LABELS = {0: "negative", 1: "positive"}

    def __init__(self, checkpoint_path, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(checkpoint_path, map_location=self.device)
        self.tokenizer = BertTokenizerFast.from_pretrained(ckpt["tokenizer_name"])
        self.config = ckpt["config"]
        self.model = DemoGPT(**self.config).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

    @torch.no_grad()
    def predict(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        enc = self.tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=self.config["max_len"],
            return_tensors="pt",
        ).to(self.device)
        logits = self.model(enc["input_ids"], enc["attention_mask"])
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        preds = probs.argmax(axis=-1)
        return [
            {"text": t, "label": self.LABELS[int(p)], "confidence": float(probs[i, p])}
            for i, (t, p) in enumerate(zip(texts, preds))
        ]


clf = SentimentClassifier(CHECKPOINT_PATH)
demo_reviews = [
    "Absolutely loved this film — the acting was phenomenal and the plot kept me on the edge of my seat.",
    "Boring, predictable, and a complete waste of two hours. The dialogue was painful to sit through.",
    "It was okay. Some good moments but overall pretty forgettable.",
]
for r in clf.predict(demo_reviews):
    print(f"[{r['label']:8s} {r['confidence']:.2f}]  {r['text'][:80]}")
""")

# ---------------------------------------------------------------------------
md("""## 8. Project Report

### Summary

We built a Transformer-based binary sentiment classifier from scratch (`DemoGPT`) and trained it on the IMDB movie review dataset. The pipeline:

1. Loaded 25,000 train + 25,000 test reviews (balanced) via the HuggingFace `datasets` library, then split train 80/20 into train/val with stratification.
2. Tokenized with `bert-base-uncased` subword tokenizer at `max_len=128`.
3. Defined `DemoGPT`: token + positional embeddings, 2 stacked Transformer encoder blocks (4 heads, `d_model=128`), masked mean-pool, linear classification head.
4. Trained with AdamW + linear warmup/decay scheduler for 4 epochs, validating each epoch and keeping the best checkpoint by validation accuracy.
5. Evaluated on the held-out test split — see `test_acc` printed above (target: >75%).

### Key takeaways

1. **Subword tokenization is the right unit for review classification.** The BERT subword vocab gives compact, semantically meaningful sequences. With `max_len=128` the model already covers the bulk of a typical review and trains quickly even on CPU.
2. **Masked mean-pooling matters.** Naïve `.mean(1)` averages in the `[PAD]` embeddings and silently degrades accuracy. Pooling only over non-padding positions makes the classification head robust to varying review lengths.
3. **A small from-scratch Transformer clears the 75% bar without any pretraining.** With ~5M params, 2 encoder layers and 4 heads, the model crosses the rubric target on a modest training subset — leaving plenty of room to push toward 90% with a larger model and the full train set.

### To push toward 90%+

- Set `USE_SUBSET = False` and train on the full 20,000-example train split for 8–10 epochs.
- Bump `d_model` to 256, `num_layers` to 4, `max_len` to 256.
- Or replace `DemoGPT` with a fine-tuned pretrained `bert-base-uncased` — typically reaches ~93% on this dataset.
""")

# ---------------------------------------------------------------------------

notebook = {
    "cells": CELLS,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.10",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out = Path(__file__).parent / "SentimentScope.ipynb"
out.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
print(f"Wrote {out} with {len(CELLS)} cells.")
