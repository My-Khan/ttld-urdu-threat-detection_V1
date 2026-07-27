"""
Traditional deep learning baselines compared against TTLD in Table 8:
CNN, LSTM, BiLSTM, GRU, and Bi-GRU. Unlike the PLM baselines, these
are trained from scratch (embedding layer + recurrent/convolutional
layers + classifier) rather than fine-tuned from a pre-trained model.

Usage
-----
    python dl_baselines.py --model bilstm
    python dl_baselines.py --model all       # runs CNN, LSTM, BiLSTM, GRU, Bi-GRU
"""

import argparse
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import Adam

import config
from data_utils import load_dataframe, split_dataframe, build_vocab, VocabDataset
from metrics_utils import compute_metrics, plot_confusion_matrix, save_results


# ---------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------
class TextCNN(nn.Module):
    """1-D CNN over word embeddings (the paper's "CNN" baseline)."""

    def __init__(self, vocab_size, embedding_dim, num_filters, filter_sizes,
                 num_classes, dropout, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.convs = nn.ModuleList([
            nn.Conv1d(embedding_dim, num_filters, kernel_size=k) for k in filter_sizes
        ])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(filter_sizes), num_classes)

    def forward(self, input_ids):
        x = self.embedding(input_ids)           # (B, T, E)
        x = x.transpose(1, 2)                    # (B, E, T)
        conv_outs = [F.relu(conv(x)) for conv in self.convs]
        pooled = [F.max_pool1d(c, c.size(2)).squeeze(2) for c in conv_outs]
        x = torch.cat(pooled, dim=1)
        x = self.dropout(x)
        return self.fc(x)


class RecurrentClassifier(nn.Module):
    """Shared implementation for LSTM, BiLSTM, GRU, and Bi-GRU baselines."""

    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers,
                 num_classes, dropout, cell_type="lstm", bidirectional=False, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        rnn_cls = nn.LSTM if cell_type == "lstm" else nn.GRU
        self.rnn = rnn_cls(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        out_dim = hidden_dim * (2 if bidirectional else 1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(out_dim, num_classes)

    def forward(self, input_ids):
        x = self.embedding(input_ids)             # (B, T, E)
        outputs, _ = self.rnn(x)                    # (B, T, H*dirs)
        pooled = outputs.mean(dim=1)                 # mean-pool over time
        pooled = self.dropout(pooled)
        return self.fc(pooled)


MODEL_BUILDERS = {
    "cnn":    lambda vocab_size, cfg: TextCNN(
        vocab_size, cfg["embedding_dim"], cfg["num_filters"], cfg["filter_sizes"],
        config.NUM_CLASSES, cfg["dropout"]),
    "lstm":   lambda vocab_size, cfg: RecurrentClassifier(
        vocab_size, cfg["embedding_dim"], cfg["hidden_dim"], cfg["num_layers"],
        config.NUM_CLASSES, cfg["dropout"], cell_type="lstm", bidirectional=False),
    "bilstm": lambda vocab_size, cfg: RecurrentClassifier(
        vocab_size, cfg["embedding_dim"], cfg["hidden_dim"], cfg["num_layers"],
        config.NUM_CLASSES, cfg["dropout"], cell_type="lstm", bidirectional=True),
    "gru":    lambda vocab_size, cfg: RecurrentClassifier(
        vocab_size, cfg["embedding_dim"], cfg["hidden_dim"], cfg["num_layers"],
        config.NUM_CLASSES, cfg["dropout"], cell_type="gru", bidirectional=False),
    "bigru":  lambda vocab_size, cfg: RecurrentClassifier(
        vocab_size, cfg["embedding_dim"], cfg["hidden_dim"], cfg["num_layers"],
        config.NUM_CLASSES, cfg["dropout"], cell_type="gru", bidirectional=True),
}

DISPLAY_NAME = {"cnn": "CNN", "lstm": "LSTM", "bilstm": "BiLSTM", "gru": "GRU", "bigru": "Bi-GRU"}


# ---------------------------------------------------------------------
# Train / eval loops
# ---------------------------------------------------------------------
def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()
        logits = model(input_ids)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        logits = model(input_ids)
        preds = torch.argmax(logits, dim=-1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())
    return all_labels, all_preds


def run_dl_baseline_experiment(model_name: str, df=None, save_ckpt: bool = True):
    assert model_name in MODEL_BUILDERS, (
        f"Unknown model '{model_name}'. Choose from {list(MODEL_BUILDERS)}"
    )
    config.set_seed()
    device = config.DEVICE
    cfg = config.DL_BASELINE_CONFIG
    print(f"\n{'=' * 70}\nTraining {DISPLAY_NAME[model_name]} baseline on {device}\n{'=' * 70}")

    if df is None:
        df = load_dataframe()
    train_df, val_df, test_df = split_dataframe(df)

    vocab = build_vocab(train_df["text"])
    print(f"Vocabulary size: {len(vocab)}")

    train_ds = VocabDataset(train_df["text"], train_df["label"], vocab, cfg["max_seq_len"])
    val_ds = VocabDataset(val_df["text"], val_df["label"], vocab, cfg["max_seq_len"])
    test_ds = VocabDataset(test_df["text"], test_df["label"], vocab, cfg["max_seq_len"])

    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"])
    test_loader = DataLoader(test_ds, batch_size=cfg["batch_size"])

    model = MODEL_BUILDERS[model_name](len(vocab), cfg).to(device)
    optimizer = Adam(model.parameters(), lr=cfg["learning_rate"])
    criterion = nn.CrossEntropyLoss()

    best_val_f1, best_state = -1.0, None
    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_labels, val_preds = evaluate(model, val_loader, device)
        val_metrics = compute_metrics(val_labels, val_preds)
        print(f"[{model_name}] epoch {epoch}/{cfg['epochs']}  "
              f"train_loss={train_loss:.4f}  val_f1={val_metrics['f1']:.2f}  "
              f"({time.time() - t0:.1f}s)")
        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    if save_ckpt:
        ckpt_path = f"{config.CHECKPOINT_DIR}/{model_name}.pt"
        torch.save(model.state_dict(), ckpt_path)
        print(f"Saved best checkpoint to {ckpt_path}")

    test_labels, test_preds = evaluate(model, test_loader, device)
    test_metrics = compute_metrics(test_labels, test_preds)
    print(f"[{model_name}] TEST  acc={test_metrics['accuracy']:.2f}  "
          f"P={test_metrics['precision']:.2f}  R={test_metrics['recall']:.2f}  "
          f"F1={test_metrics['f1']:.2f}")

    plot_confusion_matrix(
        test_labels, test_preds,
        title=f"Confusion matrix — {DISPLAY_NAME[model_name]}",
        save_path=f"{config.OUTPUT_DIR}/confusion_{model_name}.png",
    )
    save_results(DISPLAY_NAME[model_name], test_metrics, extra={"table": "Table 8 (DL baselines)"})
    return test_metrics


def main():
    parser = argparse.ArgumentParser(description="Train traditional DL baselines from Table 8")
    parser.add_argument("--model", type=str, default="all",
                         choices=list(MODEL_BUILDERS) + ["all"])
    parser.add_argument("--data", type=str, default=None)
    args = parser.parse_args()

    df = load_dataframe(args.data)
    targets = list(MODEL_BUILDERS) if args.model == "all" else [args.model]
    for name in targets:
        run_dl_baseline_experiment(name, df=df)


if __name__ == "__main__":
    main()
