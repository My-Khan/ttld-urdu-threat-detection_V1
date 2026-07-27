"""
Runs every model reported in the TTLD paper, in order, and leaves a
consolidated results table behind:

  1. Six fine-tuned PLM baselines (Table 6): mBERT, MuRIL, XLM-R, XLM-V,
     RoBERTa-U, XLM-T
  2. Five traditional deep learning baselines (Table 8): CNN, LSTM,
     BiLSTM, GRU, Bi-GRU
  3. The XLM-T-Bi-LSTM ablation and the full TTLD model (Table 6)

Each run appends a row to outputs/results.csv / outputs/results.json
and saves a confusion-matrix plot to outputs/. Checkpoints for the
best epoch (by validation F1) of every model are saved to checkpoints/.

Usage
-----
    python main.py                     # run everything (slow — six PLM
                                        # fine-tunes + 5 DL baselines + TTLD)
    python main.py --skip-plm          # skip the 6 PLM baselines
    python main.py --skip-dl           # skip the 5 traditional DL baselines
    python main.py --skip-ttld         # skip TTLD + ablation
    python main.py --data my_data.xlsx # use a different dataset file
"""

import argparse
import time

import config
from data_utils import load_dataframe
from plm_models import run_plm_experiment
from dl_baselines import run_dl_baseline_experiment
from ttld_model import run_ttld_experiment


def main():
    parser = argparse.ArgumentParser(description="Run every model reported in the TTLD paper")
    parser.add_argument("--data", type=str, default=None, help="Path to dataset.xlsx")
    parser.add_argument("--skip-plm", action="store_true")
    parser.add_argument("--skip-dl", action="store_true")
    parser.add_argument("--skip-ttld", action="store_true")
    args = parser.parse_args()

    df = load_dataframe(args.data)
    print(f"Dataset loaded: {len(df)} tweets "
          f"({(df['label'] == 1).sum()} threatening / {(df['label'] == 0).sum()} non-threatening)")

    t_start = time.time()

    if not args.skip_plm:
        for name in config.PLM_REGISTRY:
            run_plm_experiment(name, df=df)

    if not args.skip_dl:
        from dl_baselines import MODEL_BUILDERS
        for name in MODEL_BUILDERS:
            run_dl_baseline_experiment(name, df=df)

    if not args.skip_ttld:
        run_ttld_experiment("xlmt_bilstm", df=df)
        run_ttld_experiment("ttld", df=df)

    print(f"\nAll experiments finished in {(time.time() - t_start) / 60:.1f} minutes.")
    print(f"Results: {config.OUTPUT_DIR}/results.csv")
    print(f"Checkpoints: {config.CHECKPOINT_DIR}/")


if __name__ == "__main__":
    main()
