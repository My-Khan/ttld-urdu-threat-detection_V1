# TTLD — code for every model reported in the paper

Reconstructed training/evaluation code for **"TTLD: Transformer-Based
Threatening Language Detection in Urdu Social Media Text."** It covers
every model that appears in the paper's results section:

| Paper section | Models | Script |
|---|---|---|
| Table 6 | mBERT, MuRIL, XLM-R, XLM-V, RoBERTa-urdu-small, XLM-T (fine-tuned PLM baselines) | `plm_models.py` |
| Table 8 | CNN, LSTM, BiLSTM, GRU, Bi-GRU (traditional DL baselines, trained from scratch) | `dl_baselines.py` |
| Table 6 | XLM-T-Bi-LSTM (ablation) and **TTLD** (XLM-T + Bi-LSTM + Multi-Head Attention, the proposed model) | `ttld_model.py` |

`main.py` runs all of the above in sequence and leaves a single
results table behind. Everything else (`config.py`, `data_utils.py`,
`metrics_utils.py`) is shared infrastructure.

## ⚠️ Please check before you run this

1. **Dataset size mismatch.** The dataset file you attached
   (`dataset.xlsx`) has **3,564** rows (`Tweets`, `label`, `S/G`) — the
   size of the original Amjad et al. threatening-tweets corpus. The
   TTLD paper's Section 4.1 states the model was evaluated on
   **14,256** samples (7,128 threatening / 7,128 non-threatening).
   This code will run correctly on the 3,564-row file as-is, but your
   numbers won't reproduce Table 6/8's exact figures until you point
   `--data` at the larger 14,256-row file you used for the paper. As
   instructed, the `S/G` (individual/group target) column is loaded
   and immediately dropped — nothing here uses it.
2. **Traditional DL baseline hyperparameters aren't in the paper.**
   Table 1 pins down TTLD's and the PLMs' hyperparameters exactly, but
   the paper never states the embedding dimension, hidden size, or
   learning rate used for the from-scratch CNN/LSTM/BiLSTM/GRU/Bi-GRU
   baselines in Table 8. `config.py` uses reasonable, clearly-commented
   defaults (300-d embeddings, 128 hidden units, Adam @ 1e-3) — check
   `DL_BASELINE_CONFIG` and adjust if your original run used different
   values.
3. Everything else (sequence length 128, batch size 16, 10 epochs,
   dropout 0.2, Adam @ 2e-5, cross-entropy loss, 2 attention heads,
   1-layer/128-unit Bi-LSTM, 70/10/20 stratified split) is taken
   directly from Table 1 and Section 4.1/4.2 of the paper.

## Setup (Kaggle / Colab)

```bash
pip install -r requirements.txt
```

Put your dataset at `dataset.xlsx` in the working directory (or pass
`--data /path/to/file.xlsx` to any script), with columns `Tweets` and
`label` (0 = non-threatening, 1 = threatening). A GPU (T4/P100/RTX)
is strongly recommended — fine-tuning six transformer models for 10
epochs each on CPU will be very slow.

## Usage

Run everything (reproduces Tables 6 and 8 end-to-end):

```bash
python main.py
```

Run just one part:

```bash
python plm_models.py --model xlm-t          # a single PLM baseline
python plm_models.py --model all            # all six PLM baselines

python dl_baselines.py --model bilstm       # a single traditional DL baseline
python dl_baselines.py --model all          # CNN, LSTM, BiLSTM, GRU, Bi-GRU

python ttld_model.py --variant xlmt_bilstm  # ablation: XLM-T + Bi-LSTM, no attention
python ttld_model.py --variant ttld         # full TTLD model
python ttld_model.py --variant all          # both
```

Skip parts of `main.py`:

```bash
python main.py --skip-plm            # only run DL baselines + TTLD
python main.py --skip-dl --skip-plm  # only run TTLD + ablation
```

## Outputs

- `outputs/results.csv` / `outputs/results.json` — accuracy, precision,
  recall, F1 for every model run so far (each script appends/updates
  its own row; re-running a model overwrites its old row).
- `outputs/confusion_<model>.png` — per-model confusion matrix
  (mirrors Figures 2–4 in the paper).
- `checkpoints/<model>.pt` — best-epoch model weights (by validation F1).

## Architecture notes (`ttld_model.py`)

`TTLD` = XLM-T encoder → Bi-LSTM (1 layer, 128 units, bidirectional,
so 256-d output) → Multi-Head Attention (2 heads) → mean-pool over
non-padded tokens → dropout → linear classifier. Passing
`use_attention=False` reproduces the paper's "XLM-T-Bi-LSTM" ablation
row (Table 6), which strips out the attention stage to isolate the
Bi-LSTM's contribution — exactly how the paper frames the ablation
(XLM-T alone → XLM-T+Bi-LSTM → full TTLD).

## Archiving to Zenodo (for the journal's data/code availability requirement)

1. Resolve the dataset size question in `DATASET_CARD.md` first —
   the deposited data must match what Section 4.1 of the manuscript says.
2. Either (a) push this folder to a GitHub repo and connect it to
   Zenodo (zenodo.org → Account → GitHub → toggle the repo on → cut a
   GitHub Release to trigger archiving), or (b) zip this folder and
   upload it directly at zenodo.org → "New upload".
3. Fill in `CITATION.cff`'s `repository-code` and `identifiers.value`
   fields with the real GitHub URL and Zenodo DOI once you have them.
4. Add the resulting DOI to the manuscript's Data Availability and
   Code Availability statements.

## A note on reproducing exact paper numbers

Even with the correct 14,256-row dataset and matching hyperparameters,
exact scores may drift a little from the paper due to library-version
differences, GPU non-determinism in cuDNN kernels, and the specific
train/val/test split (the paper doesn't publish a fixed random seed).
`config.SEED` is fixed (42) so your own re-runs will at least be
consistent with each other.
