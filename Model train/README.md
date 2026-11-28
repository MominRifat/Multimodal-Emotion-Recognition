# Bangla Multimodal Sentiment Pipeline (Voice Data Set)

A 100% offline multimodal sentiment pipeline for Bangla speech and text using PyTorch, `sagorsarker/bangla-bert-base`, and `facebook/wav2vec2-base` across **3 sentiment classes** (`Positive`, `Negative`, `Neutral`).

## Directory Structure

```text
Model train/
├── data/
│   └── bangla_multimodal_dataset.csv  # Linked dataset CSV (points to ../<Speaker>/...)
├── models/
│   ├── bangla-bert-base/              # Local Bangla-BERT weights & tokenizer
│   └── wav2vec2-base/                 # Local Wav2Vec2 processor & weights
├── prepare_real_data.py               # Rebuilds data/bangla_multimodal_dataset.csv (zero duplication)
├── dataset.py                         # PyTorch Dataset + PyAV/Librosa decoder
├── train.py                           # 5-Fold Stratified CV training & ablation script
├── main.py                            # Quick offline verification pipeline
└── requirements.txt                   # Dependencies
```

## Quick Start (Windows PowerShell)

1. **Regenerate CSV** (after adding `Shahzadi Pos_si_0363`, `Abidur Neu_si_0429`, or `Sabekun Nahar Shefa` with `--include_shefa`):
   ```powershell
   python prepare_real_data.py
   ```
2. **Verify dataset & offline encoders**:
   ```powershell
   python main.py
   ```
3. **Train 5-Fold Cross-Validation model**:
   ```powershell
   python train.py --data_dir data --ablation_mode full_model --epochs 35 --batch_size 64
   ```
