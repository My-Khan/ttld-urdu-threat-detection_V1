"""
Fine-tunes the six pre-trained language models compared in Table 6:
mBERT, MuRIL, XLM-R, XLM-V, RoBERTa-urdu-small, and XLM-T.

Each model is fine-tuned by adding a classification head on top of
its pre-trained backbone (Section 4.2), using the hyperparameters in
Table 1: seq_len=128, batch_size=16, lr=2e-5, epochs=10, dropout=0.2,
Adam optimizer, cross-entropy loss.

Usage
-----
    python plm_models.py --model xlm-t
    python plm_models.py --model all          # runs all six, one after another
"""

import argparse
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoConfig
from torch.optim import Adam

import config
from data_utils import load_dataframe, split_dataframe, PLMDataset
from metrics_utils import compute_metrics, plot_confusion_matrix, save_results


def build_model_and_tokenizer(short_name: str):
    hf_id = config.PLM_REGISTRY[short_name]
    tokenizer = AutoTokenizer.from_pretrained(hf_id)

    model_config = AutoConfig.from_pretrained(hf_id, num_labels=config.NUM_CLASSES)
    # Apply Table 1's dropout rate wherever the architecture exposes it.
    for attr in ("hidden_dropout_prob", "classifier_dropout", "dropout"):
        if hasattr(model_config, attr):
            setattr(model_config, attr, config.DROPOUT)

    model = AutoModelForSequenceClassification.from_pretrained(hf_id, config=model_config)
    return model, tokenizer


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        labels = batch.pop("labels")

        optimizer.zero_grad()
        outputs = model(**batch)
        loss = criterion(outputs.logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        labels = batch.pop("labels")
        outputs = model(**batch)
        preds = torch.argmax(outputs.logits, dim=-1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())
    return all_labels, all_preds


def run_plm_experiment(short_name: str, df=None, save_ckpt: bool = True):
    assert short_name in config.PLM_REGISTRY, (
        f"Unknown model '{short_name}'. Choose from {list(config.PLM_REGISTRY)}"
    )
    config.set_seed()
    device = config.DEVICE
    print(f"\n{'=' * 70}\nFine-tuning {short_name} ({config.PLM_REGISTRY[short_name]}) on {device}\n{'=' * 70}")

    if df is None:
        df = load_dataframe()
    train_df, val_df, test_df = split_dataframe(df)

    model, tokenizer = build_model_and_tokenizer(short_name)
    model.to(device)

    train_ds = PLMDataset(train_df["text"], train_df["label"], tokenizer)
    val_ds = PLMDataset(val_df["text"], val_df["label"], tokenizer)
    test_ds = PLMDataset(test_df["text"], test_df["label"], tokenizer)

    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config.BATCH_SIZE)
    test_loader = DataLoader(test_ds, batch_size=config.BATCH_SIZE)

    optimizer = Adam(model.parameters(), lr=config.LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()

    best_val_f1 = -1.0
    best_state = None
    for epoch in range(1, config.EPOCHS + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_labels, val_preds = evaluate(model, val_loader, device)
        val_metrics = compute_metrics(val_labels, val_preds)
        print(f"[{short_name}] epoch {epoch}/{config.EPOCHS}  "
              f"train_loss={train_loss:.4f}  val_f1={val_metrics['f1']:.2f}  "
              f"({time.time() - t0:.1f}s)")

        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    if save_ckpt:
        ckpt_path = f"{config.CHECKPOINT_DIR}/{short_name}.pt"
        torch.save(model.state_dict(), ckpt_path)
        print(f"Saved best checkpoint to {ckpt_path}")

    test_labels, test_preds = evaluate(model, test_loader, device)
    test_metrics = compute_metrics(test_labels, test_preds)
    print(f"[{short_name}] TEST  acc={test_metrics['accuracy']:.2f}  "
          f"P={test_metrics['precision']:.2f}  R={test_metrics['recall']:.2f}  "
          f"F1={test_metrics['f1']:.2f}")

    plot_confusion_matrix(
        test_labels, test_preds,
        title=f"Confusion matrix — {short_name}",
        save_path=f"{config.OUTPUT_DIR}/confusion_{short_name}.png",
    )
    save_results(short_name, test_metrics, extra={"table": "Table 6 (PLM baselines)"})

    del model
    torch.cuda.empty_cache()
    return test_metrics


def main():
    parser = argparse.ArgumentParser(description="Fine-tune PLM baselines from Table 6")
    parser.add_argument("--model", type=str, default="all",
                         choices=list(config.PLM_REGISTRY) + ["all"],
                         help="Which PLM to fine-tune (or 'all' for every model in Table 6)")
    parser.add_argument("--data", type=str, default=None, help="Path to dataset.xlsx")
    args = parser.parse_args()

    df = load_dataframe(args.data)
    targets = list(config.PLM_REGISTRY) if args.model == "all" else [args.model]
    for name in targets:
        run_plm_experiment(name, df=df)


if __name__ == "__main__":
    main()
