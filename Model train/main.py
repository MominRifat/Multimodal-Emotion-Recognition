"""
==============================================================================
               Bangla Multimodal Machine Learning Pipeline
                  (Text + Audio Offline Feature Extraction)
==============================================================================
"""

import sys
from pathlib import Path
import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset import BanglaMultimodalDataset, create_dataloader, get_default_device
from prepare_real_data import prepare_real_dataset
from download_model import download_and_save_bangla_bert


def print_banner(title: str):
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def main():
    print_banner("1. ENVIRONMENT & DEVICE CONFIGURATION")
    device = get_default_device()
    print(f"[Device] Auto-detected best compute device: {device.type.upper()}")

    print_banner("2. CHECKING LOCAL MODEL WEIGHTS (OFFLINE)")
    model_dir = PROJECT_ROOT / "models" / "bangla-bert-base"
    if not model_dir.exists() or not any(model_dir.iterdir()):
        print(f"[*] Model not found in {model_dir}. Downloading for offline use...")
        download_and_save_bangla_bert(target_dir=str(model_dir))
    else:
        print(f"[✓] Local model verified at: {model_dir}")

    print_banner("3. PREPARING VOICE DATA SET (ZERO DUPLICATION)")
    data_dir = PROJECT_ROOT / "data"
    csv_path = data_dir / "bangla_multimodal_dataset.csv"
    if not csv_path.exists():
        prepare_real_dataset(output_dir=data_dir)
    else:
        print(f"[✓] Linked CSV found at: {csv_path}")

    print_banner("4. INITIALIZING PYTORCH DATASET")
    dataset = BanglaMultimodalDataset(
        csv_file=csv_path,
        audio_dir=PROJECT_ROOT,
        model_path=model_dir,
        text_column="text",
        audio_column="audio_path",
        max_length=64,
        device=device,
        return_dict=True,
        verify_audio_exists=True,
    )
    print(f"[✓] Successfully loaded {len(dataset)} multimodal samples.")

    print_banner("5. EXTRACTING SAMPLE FEATURES & WAVEFORMS")
    for i in range(min(len(dataset), 3)):
        sample = dataset[i]
        text = sample["text"]
        embedding = sample["text_embedding"]
        audio_path = sample["audio_path"]

        print(f"\n--- [Sample {i + 1}] ---")
        print(f"  • Bangla Text     : {text}")
        print(f"  • Audio File Path : {audio_path}")
        print(f"  • Audio Exists?   : {Path(audio_path).exists()}")
        print(f"  • Embedding Shape : {embedding.shape} (768-dimensional pooled output)")

        waveform, sr = dataset.load_audio_waveform(i, sr=16000)
        duration_sec = len(waveform) / sr
        print(f"  • Waveform        : shape={waveform.shape}, sr={sr}Hz, duration={duration_sec:.2f}s")

    print_banner("6. TESTING PYTORCH DATALOADER ITERATION")
    dataloader = create_dataloader(dataset, batch_size=2, shuffle=False)
    for batch_idx, batch in enumerate(dataloader):
        print(f"\n[Batch {batch_idx + 1}] text_emb shape={batch['text_embedding'].shape}")
        if batch_idx >= 1:
            break

    print_banner("SUCCESS: ALL MULTIMODAL COMPONENTS OPERATING 100% OFFLINE!")


if __name__ == "__main__":
    main()
