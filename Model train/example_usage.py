"""
Bangla Multimodal Machine Learning Workflow Example
"""

from pathlib import Path
from dataset import BanglaMultimodalDataset, create_dataloader
from prepare_real_data import prepare_real_dataset


def main():
    project_root = Path(__file__).resolve().parent
    data_dir = project_root / "data"
    csv_file = data_dir / "bangla_multimodal_dataset.csv"

    if not csv_file.exists():
        print("[1/4] Preparing linked CSV from Voice Data Set...")
        prepare_real_dataset(output_dir=data_dir)
    else:
        print(f"[1/4] Dataset CSV found at: {csv_file}")

    print("\n[2/4] Initializing BanglaMultimodalDataset...")
    dataset = BanglaMultimodalDataset(
        csv_file=csv_file,
        audio_dir=project_root,
        text_column="text",
        audio_column="audio_path",
        return_dict=True,
        verify_audio_exists=True,
    )
    print(f"Dataset loaded successfully with {len(dataset)} samples.")

    print("\n[3/4] Inspecting samples from the Dataset:")
    for idx in range(min(len(dataset), 3)):
        sample = dataset[idx]
        print(f"  --- Sample {idx + 1} ---")
        print(f"  Text (Bangla)      : {sample['text']}")
        print(f"  Audio Path         : {sample['audio_path']}")
        print(f"  File exists on disk: {Path(sample['audio_path']).exists()}")

    print("\n[4/4] Iterating with PyTorch DataLoader (batch_size=2):")
    loader = create_dataloader(dataset, batch_size=2, shuffle=False)
    for batch_idx, batch in enumerate(loader):
        print(f"  Batch {batch_idx + 1}: shape={batch['text_embedding'].shape}")
        if batch_idx >= 1:
            break

    print("\n=== All checks passed successfully! ===")


if __name__ == "__main__":
    main()
