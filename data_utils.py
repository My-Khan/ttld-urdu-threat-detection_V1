"""
Data loading, cleaning, splitting, and PyTorch Dataset classes.

Reads dataset.xlsx (columns: "Tweets", "label", "S/G"). The "S/G"
column (individual vs. group threat target) is loaded but dropped
immediately — it isn't used anywhere else in this codebase, matching
your instructions.
"""

import re
import collections

import pandas as pd
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset

import config


# ---------------------------------------------------------------------
# Loading + cleaning
# ---------------------------------------------------------------------
def load_dataframe(path: str = None) -> pd.DataFrame:
    path = path or config.DATA_PATH
    df = pd.read_excel(path)

    missing = {config.TEXT_COL, config.LABEL_COL} - set(df.columns)
    if missing:
        raise ValueError(f"Expected columns {missing} not found in {path}. "
                          f"Found columns: {list(df.columns)}")

    # Keep only what we need — S/G (and anything else) is intentionally dropped.
    df = df[[config.TEXT_COL, config.LABEL_COL]].copy()
    df.columns = ["text", "label"]

    df["text"] = df["text"].astype(str).map(clean_urdu_text)
    df["label"] = df["label"].astype(int)

    df = df[df["text"].str.strip().str.len() > 0].reset_index(drop=True)
    return df


_URDU_RANGE = r"\u0600-\u06FF\u0750-\u077F"  # Arabic + Arabic Supplement (covers Urdu)
_NON_URDU_JUNK = re.compile(rf"[^{_URDU_RANGE}0-9\s،۔؟!.,]")
_MULTI_SPACE = re.compile(r"\s+")

# Eastern Arabic-Indic digits -> Western Arabic digits (paper, Section 4A:
# "numerals in the Eastern Arabic-Indic system were converted to the
# Western Arabic to normalize the content").
_DIGIT_MAP = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")


def clean_urdu_text(text: str) -> str:
    text = text.translate(_DIGIT_MAP)
    text = re.sub(r"http\S+|www\.\S+", " ", text)          # URLs
    text = re.sub(r"@\w+", " ", text)                       # mentions
    text = _NON_URDU_JUNK.sub(" ", text)                     # strip non-Urdu junk/punct noise
    text = _MULTI_SPACE.sub(" ", text).strip()
    return text


# ---------------------------------------------------------------------
# Splitting — 70/10/20, stratified (Section 4.1)
# ---------------------------------------------------------------------
def split_dataframe(df: pd.DataFrame, seed: int = config.SEED):
    train_df, temp_df = train_test_split(
        df,
        test_size=(1 - config.TRAIN_FRAC),
        stratify=df["label"],
        random_state=seed,
    )
    # temp_df is 30% of the data; split it into 10% val / 20% test overall,
    # i.e. 1/3 val, 2/3 test within temp_df.
    val_frac_of_temp = config.VAL_FRAC / (config.VAL_FRAC + config.TEST_FRAC)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=(1 - val_frac_of_temp),
        stratify=temp_df["label"],
        random_state=seed,
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


# ---------------------------------------------------------------------
# Dataset for transformer / PLM models (used by mBERT, MuRIL, XLM-R,
# XLM-V, RoBERTa-U, XLM-T, and TTLD)
# ---------------------------------------------------------------------
class PLMDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len: int = config.MAX_SEQ_LEN):
        self.texts = list(texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


# ---------------------------------------------------------------------
# Vocabulary + Dataset for the traditional DL baselines (CNN, LSTM,
# BiLSTM, GRU, Bi-GRU), which are trained from scratch rather than
# fine-tuned from a PLM.
# ---------------------------------------------------------------------
PAD_TOKEN, UNK_TOKEN = "<pad>", "<unk>"


def build_vocab(texts, min_freq: int = 1):
    counter = collections.Counter()
    for t in texts:
        counter.update(t.split())
    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for tok, freq in counter.items():
        if freq >= min_freq and tok not in vocab:
            vocab[tok] = len(vocab)
    return vocab


def encode(text: str, vocab: dict, max_len: int):
    ids = [vocab.get(tok, vocab[UNK_TOKEN]) for tok in text.split()]
    ids = ids[:max_len]
    ids = ids + [vocab[PAD_TOKEN]] * (max_len - len(ids))
    return ids


class VocabDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len: int = config.MAX_SEQ_LEN):
        self.texts = list(texts)
        self.labels = list(labels)
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        ids = encode(self.texts[idx], self.vocab, self.max_len)
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


if __name__ == "__main__":
    df = load_dataframe()
    print(f"Loaded {len(df)} rows. Label distribution:\n{df['label'].value_counts()}")
    train_df, val_df, test_df = split_dataframe(df)
    print(f"Train: {len(train_df)}  Val: {len(val_df)}  Test: {len(test_df)}")
    print(train_df.head())
