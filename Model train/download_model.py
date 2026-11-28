"""
Script to download sagorsarker/bangla-bert-base and facebook/wav2vec2-base
and save them locally for 100% offline multimodal ML processing (Strictly NO APIs).
"""

import os
import sys
from pathlib import Path
from transformers import AutoTokenizer, AutoModel, AutoProcessor, Wav2Vec2Model


def download_and_save_bangla_bert(target_dir: str = "models/bangla-bert-base"):
    model_name = "sagorsarker/bangla-bert-base"
    local_path = Path(target_dir)

    print(f"[*] Bangla-BERT target directory: {local_path.resolve()}")
    if local_path.exists() and any(local_path.iterdir()):
        expected_files = ["config.json"]
        if any((local_path / f).exists() for f in expected_files):
            print(f"[+] Verified existing local Bangla-BERT model files at {local_path}.")
            return str(local_path)

    print(f"[*] Downloading '{model_name}' tokenizer and weights from HuggingFace...")
    local_path.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.save_pretrained(str(local_path))
    print(f"[+] Tokenizer successfully saved to {local_path}")

    model = AutoModel.from_pretrained(model_name)
    model.save_pretrained(str(local_path))
    print(f"[+] Model weights successfully saved to {local_path}")

    print(f"[✓] Bangla-BERT download complete! All files saved in {local_path.resolve()}")
    return str(local_path)


def download_and_save_wav2vec2(target_dir: str = "models/wav2vec2-base"):
    model_name = "facebook/wav2vec2-base"
    local_path = Path(target_dir)

    print(f"[*] Wav2Vec2 target directory: {local_path.resolve()}")
    if local_path.exists() and any(local_path.iterdir()):
        expected_files = ["config.json"]
        if any((local_path / f).exists() for f in expected_files):
            print(f"[+] Verified existing local Wav2Vec2 model files at {local_path}.")
            return str(local_path)

    print(f"[*] Downloading '{model_name}' feature extractor/processor and weights from HuggingFace...")
    local_path.mkdir(parents=True, exist_ok=True)

    processor = AutoProcessor.from_pretrained(model_name)
    processor.save_pretrained(str(local_path))
    print(f"[+] Audio Processor successfully saved to {local_path}")

    model = Wav2Vec2Model.from_pretrained(model_name)
    model.save_pretrained(str(local_path))
    print(f"[+] Audio Model weights successfully saved to {local_path}")

    print(f"[✓] Wav2Vec2 download complete! All files saved in {local_path.resolve()}")
    return str(local_path)


if __name__ == "__main__":
    download_and_save_bangla_bert()
    download_and_save_wav2vec2()
