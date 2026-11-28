"""
Bangla Multimodal Dataset with Offline Text Feature Extraction
==============================================================
Extracts text embeddings (pooled output) from Bangla text using a locally saved
HuggingFace transformer model ('sagorsarker/bangla-bert-base') along with
corresponding local audio (.mp3) file paths.

Key Characteristics:
- 100% Offline: Enforced via `local_files_only=True` to prevent any remote calls.
- Device Agnostic: Supports Apple Silicon (MPS), CUDA, and CPU automatically.
- Production-Grade: Clean typing, PyTorch DataLoader integration, and PyCharm ready.
"""

import os
from pathlib import Path
from typing import Optional, Union, Tuple, Dict, Any, List

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
import librosa


def get_default_device() -> torch.device:
    """Returns the best available compute device (MPS for Apple Silicon, CUDA for Nvidia, CPU fallback)."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class BanglaMultimodalDataset(Dataset):
    """
    Multimodal PyTorch Dataset for Bangla text and audio data.
    Extracts sentence embeddings offline using a locally saved BERT model.

    Args:
        csv_file (Union[str, Path]): Path to CSV file containing text and audio entries.
        audio_dir (Optional[Union[str, Path]]): Base directory containing the audio files.
        model_path (Union[str, Path]): Path to local folder containing Bangla BERT model & tokenizer.
        text_column (str): CSV column name for Bangla text. Default: 'text'.
        audio_column (str): CSV column name for audio paths. Default: 'audio_path'.
        max_length (int): Max token sequence length for BERT tokenizer. Default: 128.
        device (Optional[Union[str, torch.device]]): Torch device for feature extraction.
        precompute_embeddings (bool): If True, pre-computes all text embeddings during
            initialization to maximize training DataLoader throughput. Default: False.
        return_dict (bool): If True, returns a dict {'text': ..., 'text_embedding': ..., 'audio_path': ...}.
            If False, returns a tuple (text, text_embedding, audio_path). Default: False.
        verify_audio_exists (bool): If True, checks that audio files exist on disk. Default: False.
    """

    def __init__(
        self,
        csv_file: Union[str, Path],
        audio_dir: Optional[Union[str, Path]] = None,
        model_path: Union[str, Path] = "models/bangla-bert-base",
        text_column: str = "text",
        audio_column: str = "audio_path",
        max_length: int = 128,
        device: Optional[Union[str, torch.device]] = None,
        precompute_embeddings: bool = False,
        return_dict: bool = False,
        verify_audio_exists: bool = False,
    ):
        super().__init__()
        self.csv_file = Path(csv_file).resolve()
        if not self.csv_file.exists():
            raise FileNotFoundError(f"CSV dataset file not found: {self.csv_file}")

        self.audio_dir = Path(audio_dir).resolve() if audio_dir is not None else self.csv_file.parent
        self.model_path = Path(model_path).resolve()
        self.text_column = text_column
        self.audio_column = audio_column
        self.max_length = max_length
        self.return_dict = return_dict
        self.precompute_embeddings = precompute_embeddings

        # Device configuration
        self.device = torch.device(device) if device is not None else get_default_device()

        # Load CSV with UTF-8 encoding for Bangla Unicode text
        try:
            self.df = pd.read_csv(self.csv_file, encoding="utf-8")
        except UnicodeDecodeError:
            self.df = pd.read_csv(self.csv_file, encoding="utf-8-sig")

        # Validate required columns
        for col in (self.text_column, self.audio_column):
            if col not in self.df.columns:
                raise KeyError(
                    f"Column '{col}' not found in CSV. Available columns: {list(self.df.columns)}"
                )

        # Drop invalid / missing rows
        initial_count = len(self.df)
        self.df = self.df.dropna(subset=[self.text_column, self.audio_column]).reset_index(drop=True)
        if len(self.df) < initial_count:
            print(f"[Dataset] Dropped {initial_count - len(self.df)} rows containing missing values.")

        self.df[self.text_column] = self.df[self.text_column].astype(str)

        # Load Tokenizer & Model strictly offline
        self._load_local_model()

        if verify_audio_exists:
            self._verify_audio_files()

        # Optional precomputation for high-performance training loops
        self._cached_embeddings: Optional[torch.Tensor] = None
        if self.precompute_embeddings:
            self._precompute_all_embeddings()

    def _load_local_model(self) -> None:
        """
        Loads the Bangla BERT model and tokenizer strictly from the local filesystem.
        `local_files_only=True` guarantees zero network calls.
        """
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Local model directory not found at: {self.model_path}\n"
                f"Please run 'python download_model.py' to download the weights first."
            )

        print(f"[Dataset] Loading offline model from: {self.model_path} on device: {self.device}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.model_path),
            local_files_only=True
        )
        self.model = AutoModel.from_pretrained(
            str(self.model_path),
            local_files_only=True
        )
        self.model.to(self.device)
        self.model.eval()

    def _resolve_audio_path(self, raw_audio_entry: str) -> str:
        """Resolves relative audio filenames against audio_dir, csv parent, and project root."""
        entry_path = Path(raw_audio_entry)
        if entry_path.is_absolute() and entry_path.exists():
            return str(entry_path)
        for base in (self.audio_dir, self.csv_file.parent, self.csv_file.parent.parent, Path(__file__).resolve().parent):
            cand = (base / entry_path).resolve()
            if cand.exists():
                return str(cand)
        return str((self.csv_file.parent.parent / entry_path).resolve())

    def _verify_audio_files(self) -> None:
        """Verifies existence of all audio files referenced in the CSV."""
        missing = []
        for idx in range(len(self.df)):
            audio_path = self._resolve_audio_path(self.df.iloc[idx][self.audio_column])
            if not os.path.exists(audio_path):
                missing.append(audio_path)
        if missing:
            print(f"[Warning] {len(missing)} audio files not found on disk. First missing: {missing[0]}")
        else:
            print(f"[Dataset] Verified all {len(self.df)} audio files exist on disk.")

    def _extract_pooled_embedding(self, text: str) -> torch.Tensor:
        """
        Tokenizes Bangla text and extracts the pooled output embedding [768] offline.
        Uses torch.no_grad() and evaluation mode for inference.
        """
        with torch.no_grad():
            encoded = self.tokenizer(
                text,
                padding="max_length",
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt"
            )
            input_ids = encoded["input_ids"].to(self.device)
            attention_mask = encoded["attention_mask"].to(self.device)

            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)

            # In BertModel, outputs.pooler_output is the [CLS] representation passed through
            # a linear layer and tanh activation, shape: [batch_size, hidden_size] (e.g. [1, 768])
            if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
                pooled = outputs.pooler_output.squeeze(0).cpu()
            else:
                # Fallback: extract [CLS] token from last_hidden_state
                pooled = outputs.last_hidden_state[:, 0, :].squeeze(0).cpu()

        return pooled

    def _precompute_all_embeddings(self) -> None:
        """Precomputes text embeddings for all rows to speed up DataLoader iteration."""
        print(f"[Dataset] Precomputing offline embeddings for {len(self.df)} samples...")
        all_embeddings = []
        batch_size = 16
        texts = self.df[self.text_column].tolist()

        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i : i + batch_size]
                encoded = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt"
                ).to(self.device)

                outputs = self.model(**encoded)
                if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
                    batch_pooled = outputs.pooler_output.cpu()
                else:
                    batch_pooled = outputs.last_hidden_state[:, 0, :].cpu()
                all_embeddings.append(batch_pooled)

        self._cached_embeddings = torch.cat(all_embeddings, dim=0)
        print(f"[Dataset] Precomputed embeddings shape: {self._cached_embeddings.shape}")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Union[Tuple[str, torch.Tensor, str], Dict[str, Any]]:
        """
        Retrieves a multimodal sample.

        Returns:
            Tuple[str, torch.Tensor, str]:
                (text_string, text_embedding_tensor, audio_file_path) if return_dict=False
            Dict[str, Any]:
                {
                    'text': text_string,
                    'text_embedding': text_embedding_tensor, # shape: [768]
                    'audio_path': audio_file_path
                } if return_dict=True
        """
        if torch.is_tensor(idx):
            idx = idx.tolist()

        row = self.df.iloc[idx]
        text_str = row[self.text_column]
        audio_path_str = self._resolve_audio_path(row[self.audio_column])

        # Obtain text embedding (either from precomputed cache or computed on-the-fly)
        if self._cached_embeddings is not None:
            text_embedding = self._cached_embeddings[idx]
        else:
            text_embedding = self._extract_pooled_embedding(text_str)

        if self.return_dict:
            return {
                "text": text_str,
                "text_embedding": text_embedding,
                "audio_path": audio_path_str,
            }
        return text_str, text_embedding, audio_path_str

    def load_audio_waveform(self, idx: int, sr: Optional[int] = 16000) -> Tuple[Any, int]:
        """
        Offline helper to decode the audio file to float32 mono waveform array.
        Uses PyAV first (supports .mp3, .m4a, .mp4, AAC-in-MP3 without system ffmpeg)
        and falls back to Librosa if needed.
        """
        if self.return_dict:
            audio_path = self[idx]["audio_path"]
        else:
            _, _, audio_path = self[idx]
        target_sr = sr or 16000
        try:
            import av
            import numpy as np
            container = av.open(audio_path)
            resampler = av.AudioResampler(format="fltp", layout="mono", rate=target_sr)
            chunks = []
            for pkt in container.demux(audio=0):
                try:
                    for frame in pkt.decode():
                        for resampled in resampler.resample(frame):
                            chunks.append(resampled.to_ndarray().flatten())
                except Exception:
                    continue
            container.close()
            if chunks:
                return np.concatenate(chunks).astype(np.float32), target_sr
        except Exception:
            pass
        waveform, sample_rate = librosa.load(audio_path, sr=target_sr)
        return waveform, sample_rate


def create_dataloader(
    dataset: BanglaMultimodalDataset,
    batch_size: int = 2,
    shuffle: bool = False,
    num_workers: int = 0,
) -> DataLoader:
    """Creates a standard PyTorch DataLoader for the dataset."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )
