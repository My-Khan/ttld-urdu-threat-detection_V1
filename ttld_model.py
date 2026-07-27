"""
The proposed TTLD architecture (Section 3.2, Figure 1):

    XLM-T (encoder, 12 layers / 768 hidden, Section 3.2.1)
        -> Bi-LSTM (1 layer, 128 units, Section 3.2.2, Eq. 1-3)
        -> Multi-Head Attention (2 heads, Section 3.2.3)
        -> mean/attention-pooled representation -> Linear classifier

Also implements the "XLM-T-Bi-LSTM" ablation reported in Table 6
(TTLD without the MHA layer, i.e. the second stage of the ablation:
XLM-T alone -> XLM-T+Bi-LSTM -> full TTLD), toggled with
`use_attention=False`.

Usage
-----
    python ttld_model.py --variant ttld              # full model
    python ttld_model.py --variant xlmt_bilstm        # ablation (no MHA)
    python ttld_model.py --variant all                # both, one after another
"""

import argparse
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam
from transformers import AutoTokenizer, AutoModel, AutoConfig

import config
from data_utils import load_dataframe, split_dataframe, PLMDataset
from metrics_utils import compute_metrics, plot_confusion_matrix, save_results


class TTLD(nn.Module):
    """
    XLM-T encoder -> Bi-LSTM -> (optional) Multi-Head Attention -> classifier.

    Set `use_attention=False` to reproduce the "XLM-T-Bi-LSTM" ablation
    row from Table 6; leave it True (default) for the full TTLD model.
    """

    def __init__(self,
                 backbone_name: str = config.TTLD_BACKBONE,
                 lstm_hidden: int = config.BILSTM_HIDDEN,
                 lstm_layers: int = config.BILSTM_LAYERS,
                 num_attention_heads: int = config.NUM_ATTENTION_HEADS,
                 dropout: float = config.DROPOUT,
                 num_classes: int = config.NUM_CLASSES,
                 use_attention: bool = True,
                 freeze_backbone: bool = False):
        super().__init__()
        self.use_attention = use_attention

        backbone_config = AutoConfig.from_pretrained(backbone_name)
        self.encoder = AutoModel.from_pretrained(backbone_name, config=backbone_config)
        hidden_size = backbone_config.hidden_size  # 768 for XLM-T base

        if freeze_backbone:
            for p in self.encoder.parameters():
                p.requires_grad = False

        # 3.2.2 Bi-LSTM: two LSTM layers (fwd + bwd) whose outputs are
        # concatenated (Eq. 3: H_t^BiLSTM = h_t^f (+) h_t^b)
        self.bilstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        bilstm_out_dim = lstm_hidden * 2  # concatenated fwd/bwd

        # 3.2.3 Multi-Head Attention over the Bi-LSTM's sequence output,
        # refining which input segments matter most for the prediction.
        if self.use_attention:
            self.attention = nn.MultiheadAttention(
                embed_dim=bilstm_out_dim,
                num_heads=num_attention_heads,
                dropout=dropout,
                batch_first=True,
            )

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(bilstm_out_dim, num_classes)

    def forward(self, input_ids, attention_mask=None):
        encoder_out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        token_embeddings = encoder_out.last_hidden_state          # (B, T, 768)

        lstm_out, _ = self.bilstm(token_embeddings)                 # (B, T, 2*H)

        key_padding_mask = None
        if attention_mask is not None:
            key_padding_mask = attention_mask == 0                   # True where padded

        if self.use_attention:
            attn_out, _ = self.attention(
                lstm_out, lstm_out, lstm_out,
                key_padding_mask=key_padding_mask,
            )
            sequence_repr = attn_out
        else:
            sequence_repr = lstm_out

        # Mean-pool over non-padded timesteps to get a single sentence vector.
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).float()
            summed = (sequence_repr * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1e-9)
            pooled = summed / counts
        else:
            pooled = sequence_repr.mean(dim=1)

        pooled = self.dropout(pooled)
        return self.classifier(pooled)


# ---------------------------------------------------------------------
# Train / eval loops (identical protocol to plm_models.py, so results
# are directly comparable to Table 6)
# ---------------------------------------------------------------------
def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()
        logits = model(input_ids, attention_mask)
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
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        logits = model(input_ids, attention_mask)
        preds = torch.argmax(logits, dim=-1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())
    return all_labels, all_preds


VARIANTS = {
    "ttld": dict(use_attention=True, display="TTLD"),
    "xlmt_bilstm": dict(use_attention=False, display="XLM-T-Bi-LSTM"),
}


def run_ttld_experiment(variant: str, df=None, save_ckpt: bool = True):
    assert variant in VARIANTS, f"Unknown variant '{variant}'. Choose from {list(VARIANTS)}"
    config.set_seed()
    device = config.DEVICE
    display = VARIANTS[variant]["display"]
    print(f"\n{'=' * 70}\nTraining {display} on {device}\n{'=' * 70}")

    if df is None:
        df = load_dataframe()
    train_df, val_df, test_df = split_dataframe(df)

    tokenizer = AutoTokenizer.from_pretrained(config.TTLD_BACKBONE)
    model = TTLD(use_attention=VARIANTS[variant]["use_attention"]).to(device)

    train_ds = PLMDataset(train_df["text"], train_df["label"], tokenizer)
    val_ds = PLMDataset(val_df["text"], val_df["label"], tokenizer)
    test_ds = PLMDataset(test_df["text"], test_df["label"], tokenizer)

    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config.BATCH_SIZE)
    test_loader = DataLoader(test_ds, batch_size=config.BATCH_SIZE)

    optimizer = Adam(model.parameters(), lr=config.LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()

    best_val_f1, best_state = -1.0, None
    for epoch in range(1, config.EPOCHS + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_labels, val_preds = evaluate(model, val_loader, device)
        val_metrics = compute_metrics(val_labels, val_preds)
        print(f"[{variant}] epoch {epoch}/{config.EPOCHS}  "
              f"train_loss={train_loss:.4f}  val_f1={val_metrics['f1']:.2f}  "
              f"({time.time() - t0:.1f}s)")
        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    if save_ckpt:
        ckpt_path = f"{config.CHECKPOINT_DIR}/{variant}.pt"
        torch.save(model.state_dict(), ckpt_path)
        print(f"Saved best checkpoint to {ckpt_path}")

    test_labels, test_preds = evaluate(model, test_loader, device)
    test_metrics = compute_metrics(test_labels, test_preds)
    print(f"[{variant}] TEST  acc={test_metrics['accuracy']:.2f}  "
          f"P={test_metrics['precision']:.2f}  R={test_metrics['recall']:.2f}  "
          f"F1={test_metrics['f1']:.2f}")

    plot_confusion_matrix(
        test_labels, test_preds,
        title=f"Confusion matrix — {display}",
        save_path=f"{config.OUTPUT_DIR}/confusion_{variant}.png",
    )
    save_results(display, test_metrics, extra={"table": "Table 6 / Table 8 (proposed model + ablation)"})
    return test_metrics


def main():
    parser = argparse.ArgumentParser(description="Train TTLD and its Bi-LSTM-only ablation")
    parser.add_argument("--variant", type=str, default="all",
                         choices=list(VARIANTS) + ["all"])
    parser.add_argument("--data", type=str, default=None)
    args = parser.parse_args()

    df = load_dataframe(args.data)
    targets = list(VARIANTS) if args.variant == "all" else [args.variant]
    for v in targets:
        run_ttld_experiment(v, df=df)


if __name__ == "__main__":
    main()
