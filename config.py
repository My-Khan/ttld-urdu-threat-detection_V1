"""
Central configuration for the TTLD experiments.

All values here are taken directly from the paper
("TTLD: Transformer-Based Threatening Language Detection in Urdu
Social Media Text") — Table 1 (hyperparameters) and Section 4.1
(data split). Where the paper does not pin down a value (e.g. the
embedding size used for the traditional CNN/LSTM/GRU baselines),
a clearly-commented, sensible default is used instead — check the
"NOT SPECIFIED IN PAPER" comments and adjust if your original run
used something different.
"""

import os
import random
import numpy as np
import torch

# ---------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------
SEED = 42


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------
DATA_PATH = os.environ.get("TTLD_DATA_PATH", "dataset.xlsx")
TEXT_COL = "Tweets"
LABEL_COL = "label"
# The dataset also has an "S/G" (individual vs. group target) column.
# It is not used anywhere in this codebase, per your instructions.
IGNORED_COLS = ["S/G"]

OUTPUT_DIR = "outputs"
CHECKPOINT_DIR = "checkpoints"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# ---------------------------------------------------------------------
# Data split — Section 4.1: train 70% / val 10% / test 20%, stratified
# ---------------------------------------------------------------------
TRAIN_FRAC = 0.70
VAL_FRAC = 0.10
TEST_FRAC = 0.20

# ---------------------------------------------------------------------
# Table 1 — Hyperparameters used for TTLD and, for fair comparison,
# for every PLM baseline (Section 4.2: "every baseline ... was trained
# on the same 70/10/20 split, with the same maximum sequence length
# (128), batch size (16) ... as TTLD").
# ---------------------------------------------------------------------
MAX_SEQ_LEN = 128
BATCH_SIZE = 16
EPOCHS = 10
LEARNING_RATE = 2e-5
DROPOUT = 0.2
OPTIMIZER = "adam"
LOSS_FN = "cross_entropy"
NUM_ATTENTION_HEADS = 2          # MHA heads in TTLD (best setting, Table 5)
BILSTM_HIDDEN = 128               # "1 layer with 128" units (Table 1)
BILSTM_LAYERS = 1
NUM_CLASSES = 2

# ---------------------------------------------------------------------
# 3.1 — Pre-trained language models fine-tuned in the paper (Table 6)
# HF model identifiers, verified against the Hugging Face Hub.
# ---------------------------------------------------------------------
PLM_REGISTRY = {
    "mbert":     "bert-base-multilingual-cased",
    "muril":     "google/muril-base-cased",
    "xlm-r":     "xlm-roberta-base",
    "xlm-v":     "facebook/xlm-v-base",
    "roberta-u": "urduhack/roberta-urdu-small",   # monolingual Urdu model
    "xlm-t":     "cardiffnlp/twitter-xlm-roberta-base",  # domain-specific (Twitter)
}

# The backbone TTLD is built on (Section 3.2 / 3.2.1)
TTLD_BACKBONE = PLM_REGISTRY["xlm-t"]

# ---------------------------------------------------------------------
# 5.4 — Traditional deep learning baselines (Table 8): CNN, LSTM,
# BiLSTM, GRU, Bi-GRU. The paper does not specify the embedding
# dimension / vocabulary size / hidden sizes for these baselines
# (unlike the PLMs, which reuse Table 1's settings). The values below
# are standard choices for this kind of from-scratch baseline and are
# clearly marked so you can change them if your original run used
# different numbers.
# ---------------------------------------------------------------------
DL_BASELINE_CONFIG = {
    "vocab_size": None,        # filled in at runtime from the training vocabulary
    "embedding_dim": 300,      # NOT SPECIFIED IN PAPER — matches the 300-d fastText
                                # dimensionality used for Urdu embeddings elsewhere
                                # in this line of work (Amjad et al., dataset paper).
    "hidden_dim": 128,         # NOT SPECIFIED IN PAPER — kept equal to TTLD's Bi-LSTM
                                # width (Table 1) for a like-for-like comparison.
    "num_filters": 100,        # NOT SPECIFIED IN PAPER — standard TextCNN default.
    "filter_sizes": [3, 4, 5], # NOT SPECIFIED IN PAPER — standard TextCNN default.
    "num_layers": 1,
    "dropout": DROPOUT,
    "max_seq_len": MAX_SEQ_LEN,
    "batch_size": BATCH_SIZE,
    "epochs": EPOCHS,
    "learning_rate": 1e-3,     # NOT SPECIFIED IN PAPER — 2e-5 is a transformer
                                # fine-tuning LR and is too low for training an
                                # embedding+RNN/CNN stack from scratch; 1e-3 with
                                # Adam is the standard choice for this setting.
}

LABEL_NAMES = {0: "Non-threatening", 1: "Threatening"}
