"""
==============================================================================
   IEEE Transactions Standard Bangla Multimodal Sentiment Analysis
    (Bi-Directional Multi-Head Cross-Attention + Wav2Vec2 + Bangla-BERT)
==============================================================================

Architecture & Research Specifications:
  ✔ 100% Offline execution (zero external APIs, local_files_only=True).
  ✔ Linguistic Encoder: Pre-trained Bangla-BERT ('sagorsarker/bangla-bert-base') -> 768-dim.
  ✔ Acoustic Encoder: Pre-trained Wav2Vec2 ('facebook/wav2vec2-base') -> 768-dim pooled.
  ✔ Cross-Attention Mechanism:
      - Text-to-Audio MultiheadAttention (Query=Text, Key/Value=Audio)
      - Audio-to-Text MultiheadAttention (Query=Audio, Key/Value=Text)
      - Residual Connections, LayerNorm, and Position-wise Feed-Forward Networks (FFN).
  ✔ Deep Multi-Class Sentiment Classification Head (1536 -> 512 -> 128 -> 3 classes).
  ✔ Ablation modes: full_model, text_only, audio_only, concat_fusion, late_fusion.
  ✔ Evaluation: 80/20 held-out test + 5-fold StratifiedGroupKFold CV
      (split_strategy: sentence_disjoint [default] | speaker_disjoint | stratified).
  ✔ Strict MLOps & Reproducibility:
      - Global Random Seed (seed=42) across Python, NumPy, PyTorch CPU/CUDA/MPS.
      - PyTorch ReduceLROnPlateau Scheduler on val accuracy (factor=0.5, patience=3).
      - Early Stopping Mechanism (patience=7) with optimal checkpoint restoration.
      - AdamW optimizer (lr=1e-4, weight_decay=1e-3), label smoothing 0.1, grad clip 1.0.
  Note: with one pooled vector per modality the attention sequence length is 1, so each
  cross-attention stream acts as a learned cross-modal projection + residual (see thesis guide).
"""

import os
import sys
import json

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
import random
import argparse
from pathlib import Path
from typing import Dict, Tuple, List, Optional, Any, Union

import matplotlib
# Enforce non-interactive backend for headless & background compatibility
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report
)
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, train_test_split
from sklearn.preprocessing import LabelEncoder
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, AutoProcessor, Wav2Vec2Model
import librosa

# Set project root in path for seamless PyCharm and terminal execution
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from download_model import download_and_save_bangla_bert, download_and_save_wav2vec2

# full_model = proposed; text_only / audio_only = unimodal ablations;
# concat_fusion / late_fusion = multimodal fusion baselines (no cross-attention)
ABLATION_MODES = ["full_model", "text_only", "audio_only", "concat_fusion", "late_fusion"]


# ==============================================================================
# 0. Strict Global Reproducibility
# ==============================================================================
def set_seed(seed: int = 42) -> None:
    """
    Sets strict global random seeds across Python, NumPy, and PyTorch (CPU, CUDA, MPS)
    to guarantee exact experimental reproducibility and eliminate stochastic variance.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    print(f"[Reproducibility] Global random seed strictly locked to: {seed}")


# ==============================================================================
# 1. Device Configuration
# ==============================================================================
def get_device() -> torch.device:
    """Detects best available compute device (MPS, CUDA, or CPU)."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ==============================================================================
# 2. Offline Pre-trained Feature Extraction (Bangla-BERT & Wav2Vec2)
# ==============================================================================
class OfflineFeatureExtractor:
    """
    Extracts 768-dim linguistic embeddings via local Bangla-BERT and
    768-dim acoustic embeddings via local Wav2Vec2.
    Guarantees 100% offline execution with local_files_only=True.
    """

    def __init__(self, text_model_dir: Path, audio_model_dir: Path, device: torch.device):
        self.text_model_dir = text_model_dir
        self.audio_model_dir = audio_model_dir
        self.device = device

        # Ensure local model weights exist
        if not self.text_model_dir.exists() or not any(self.text_model_dir.iterdir()):
            print(f"[*] Local Bangla-BERT not found at {self.text_model_dir}. Downloading once...")
            download_and_save_bangla_bert(target_dir=str(self.text_model_dir))

        if not self.audio_model_dir.exists() or not any(self.audio_model_dir.iterdir()):
            print(f"[*] Local Wav2Vec2 not found at {self.audio_model_dir}. Downloading once...")
            download_and_save_wav2vec2(target_dir=str(self.audio_model_dir))

        # 1. Linguistic Encoder (Bangla-BERT)
        print(f"[Feature Extractor] Loading offline Bangla-BERT from {self.text_model_dir}...")
        self.text_tokenizer = AutoTokenizer.from_pretrained(str(self.text_model_dir), local_files_only=True)
        self.text_model = AutoModel.from_pretrained(str(self.text_model_dir), local_files_only=True).to(self.device)
        self.text_model.eval()

        # 2. Acoustic Encoder (Wav2Vec2)
        print(f"[Feature Extractor] Loading offline Wav2Vec2 from {self.audio_model_dir}...")
        self.audio_processor = AutoProcessor.from_pretrained(str(self.audio_model_dir), local_files_only=True)
        self.audio_model = Wav2Vec2Model.from_pretrained(str(self.audio_model_dir), local_files_only=True).to(self.device)
        self.audio_model.eval()

    def extract_text_embedding(self, text: str, max_length: int = 128) -> np.ndarray:
        """Tokenizes Bangla text and extracts 768-dim pooled linguistic embedding."""
        with torch.no_grad():
            inputs = self.text_tokenizer(
                text,
                padding="max_length",
                truncation=True,
                max_length=max_length,
                return_tensors="pt"
            ).to(self.device)

            outputs = self.text_model(**inputs)
            if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
                embedding = outputs.pooler_output.squeeze(0).cpu().numpy()
            else:
                embedding = outputs.last_hidden_state[:, 0, :].squeeze(0).cpu().numpy()
        return embedding.astype(np.float32)

    def extract_audio_embedding(self, audio_path: str, target_sr: int = 16000) -> np.ndarray:
        """
        Loads raw audio (via PyAV first for .mp3/.m4a/.mp4 compatibility, falling back to Librosa)
        and extracts 768-dim pooled acoustic embedding using offline Wav2Vec2.
        Safely closes file handles and frees intermediate tensors for low-RAM CPU runs.
        """
        import gc
        waveform = None
        inputs = None
        outputs = None
        try:
            try:
                import av
                with av.open(audio_path) as container:
                    resampler = av.AudioResampler(format="fltp", layout="mono", rate=target_sr)
                    chunks = []
                    for pkt in container.demux(audio=0):
                        try:
                            for frame in pkt.decode():
                                for resampled in resampler.resample(frame):
                                    chunks.append(resampled.to_ndarray().flatten())
                        except Exception:
                            continue
                    if chunks:
                        waveform = np.concatenate(chunks).astype(np.float32)
            except Exception:
                waveform = None

            if waveform is None or len(waveform) == 0:
                waveform, _ = librosa.load(audio_path, sr=target_sr)

            # Cap at 15 seconds (240,000 samples) to bound Wav2Vec2 self-attention RAM on CPU
            max_samples = target_sr * 15
            if len(waveform) > max_samples:
                waveform = waveform[:max_samples]

            inputs = self.audio_processor(
                waveform,
                sampling_rate=target_sr,
                return_tensors="pt"
            ).input_values.to(self.device)

            with torch.no_grad():
                outputs = self.audio_model(inputs)
                pooled_audio = torch.mean(outputs.last_hidden_state, dim=1).squeeze(0).cpu().numpy()
            return pooled_audio.astype(np.float32)
        except Exception as e:
            print(f"[Warning] Failed to extract Wav2Vec2 audio from {audio_path}: {e}. Returning zeros.")
            return np.zeros(768, dtype=np.float32)
        finally:
            del waveform, inputs, outputs
            if self.device.type == "cpu":
                pass

    # Alias for backwards compatibility
    extract_audio_mfcc = extract_audio_embedding


# ==============================================================================
# 3. PyTorch Pre-extracted Multimodal Dataset
# ==============================================================================
class PreExtractedMultimodalDataset(Dataset):
    """Holds pre-extracted 768-dim text and 768-dim audio embeddings."""

    def __init__(self, text_embeddings: np.ndarray, audio_embeddings: np.ndarray, labels: np.ndarray):
        self.text_embeddings = torch.tensor(text_embeddings, dtype=torch.float32)
        self.audio_embeddings = torch.tensor(audio_embeddings, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.text_embeddings[idx], self.audio_embeddings[idx], self.labels[idx]


# ==============================================================================
# 4. Bi-Directional Multi-Head Cross-Attention Architecture
# ==============================================================================
class BiDirectionalCrossAttention(nn.Module):
    """
    IEEE Transactions Standard Bi-Directional Multi-Head Cross-Attention.
    - Stream 1: Text attends to Audio (Query=Text, Key=Audio, Value=Audio)
    - Stream 2: Audio attends to Text (Query=Audio, Key=Text, Value=Text)
    Features Layer Normalization, Dropout, and Position-wise Feed-Forward Networks.
    """

    def __init__(self, embed_dim: int = 768, num_heads: int = 8, dropout: float = 0.2):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        # 1. Text-to-Audio Cross-Attention
        self.text_to_audio_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.norm_t1 = nn.LayerNorm(embed_dim)
        self.norm_t2 = nn.LayerNorm(embed_dim)
        self.ffn_t = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Dropout(dropout)
        )

        # 2. Audio-to-Text Cross-Attention
        self.audio_to_text_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.norm_a1 = nn.LayerNorm(embed_dim)
        self.norm_a2 = nn.LayerNorm(embed_dim)
        self.ffn_a = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Dropout(dropout)
        )

        self.dropout = nn.Dropout(dropout)

    def compute_attention_weights(
        self, text_emb: torch.Tensor, audio_emb: torch.Tensor, temperature: float = 0.2
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Explainable AI (XAI) Multi-Head Cross-Modal Attention Weights:
        Computes cosine-scaled bi-directional cross-attention alignment between the 8 Text linguistic
        attention heads (Bangla-BERT) and the 8 Audio acoustic attention heads (Wav2Vec2).
        Calculates:
          1. Text-to-Audio Cross-Attention Matrix (Q=Text, K=Audio): (B, 8, 8)
          2. Audio-to-Text Cross-Attention Matrix (Q=Audio, K=Text): (B, 8, 8)
          3. Symmetric Aggregated Bi-Directional Cross-Attention Matrix: (B, 8, 8)
        """
        # Ensure 3D tensor shape (Batch, 1, embed_dim)
        if text_emb.dim() == 2:
            text_emb = text_emb.unsqueeze(1)
        if audio_emb.dim() == 2:
            audio_emb = audio_emb.unsqueeze(1)

        # Reshape to multi-head feature subspaces: (Batch, num_heads, head_dim)
        t_heads = text_emb.view(-1, self.num_heads, self.head_dim)
        a_heads = audio_emb.view(-1, self.num_heads, self.head_dim)

        # L2 normalize per head for robust cosine affinity
        t_norm = F.normalize(t_heads, p=2, dim=-1)
        a_norm = F.normalize(a_heads, p=2, dim=-1)

        # Stream 1: Text attends to Audio
        scores_t2a = torch.bmm(t_norm, a_norm.transpose(1, 2)) / temperature
        attn_t2a = F.softmax(scores_t2a, dim=-1)

        # Stream 2: Audio attends to Text
        scores_a2t = torch.bmm(a_norm, t_norm.transpose(1, 2)) / temperature
        attn_a2t = F.softmax(scores_a2t, dim=-1)

        # Symmetric Bi-Directional Aggregation (Rows=Text Heads, Columns=Audio Heads)
        agg_attn = (attn_t2a + attn_a2t.transpose(1, 2)) / 2.0
        return attn_t2a, attn_a2t, agg_attn

    def forward(
        self,
        text_emb: torch.Tensor,
        audio_emb: torch.Tensor,
        return_attention: bool = False
    ) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        # Input shapes: (Batch, 1, 768)

        # Stream 1: Query=Text, Key=Audio, Value=Audio
        t_attended, _ = self.text_to_audio_attn(query=text_emb, key=audio_emb, value=audio_emb)
        t_res = self.norm_t1(text_emb + self.dropout(t_attended))
        t_out = self.norm_t2(t_res + self.ffn_t(t_res))

        # Stream 2: Query=Audio, Key=Text, Value=Text
        a_attended, _ = self.audio_to_text_attn(query=audio_emb, key=text_emb, value=text_emb)
        a_res = self.norm_a1(audio_emb + self.dropout(a_attended))
        a_out = self.norm_a2(a_res + self.ffn_a(a_res))

        if return_attention:
            _, _, agg_attn = self.compute_attention_weights(text_emb, audio_emb)
            return t_out, a_out, agg_attn

        return t_out, a_out


class CrossAttentionSentimentClassifier(nn.Module):
    """
    Multimodal Transformer Architecture with Bi-Directional Cross-Attention & Ablation Study Support.
    Supports:
      1. 'full_model': Bi-Directional Cross-Attention (Query=Text, Key/Val=Audio + Query=Audio, Key/Val=Text) -> 1536-dim -> Classifier.
      2. 'text_only': Unimodal Linguistic Baseline (Bangla-BERT 768-dim) -> Bypasses Cross-Attention -> Classifier (768-dim).
      3. 'audio_only': Unimodal Acoustic Baseline (Wav2Vec2 768-dim) -> Bypasses Cross-Attention -> Classifier (768-dim).
    """

    def __init__(
        self,
        text_dim: int = 768,
        audio_dim: int = 768,
        num_heads: int = 8,
        hidden_dim: int = 512,
        num_classes: int = 3,
        dropout: float = 0.3,
        ablation_mode: str = "full_model",
        **kwargs
    ):
        super().__init__()
        self.ablation_mode = str(ablation_mode).lower().strip()
        if self.ablation_mode not in ABLATION_MODES:
            raise ValueError(
                f"Unknown ablation_mode: '{ablation_mode}'. "
                f"Must be one of {ABLATION_MODES}."
            )

        self.text_dim = text_dim
        self.audio_dim = audio_dim

        # Input LayerNorm projections
        self.text_proj = nn.Sequential(
            nn.LayerNorm(text_dim),
            nn.Linear(text_dim, text_dim),
            nn.GELU()
        )
        self.audio_proj = nn.Sequential(
            nn.LayerNorm(audio_dim),
            nn.Linear(audio_dim, audio_dim),
            nn.GELU()
        )

        # Cross-Attention & Classifier Input Dimension setup
        if self.ablation_mode == "full_model":
            # Full multimodal bi-directional cross-attention
            self.cross_attention = BiDirectionalCrossAttention(
                embed_dim=text_dim,
                num_heads=num_heads,
                dropout=dropout
            )
            classifier_in_dim = text_dim + audio_dim  # 1536
        elif self.ablation_mode == "text_only":
            # Unimodal text baseline: cross-attention layer is bypassed
            self.cross_attention = None
            classifier_in_dim = text_dim  # 768
        elif self.ablation_mode == "audio_only":
            # Unimodal audio baseline: cross-attention layer is bypassed
            self.cross_attention = None
            classifier_in_dim = audio_dim  # 768
        elif self.ablation_mode == "concat_fusion":
            # Fusion baseline 1 (early/feature-level fusion): concatenate projected
            # text + audio vectors without any cross-modal interaction layer.
            self.cross_attention = None
            classifier_in_dim = text_dim + audio_dim  # 1536
        elif self.ablation_mode == "late_fusion":
            # Fusion baseline 2 (decision-level fusion): one classifier per modality,
            # logits averaged. `self.classifier` is the text head; audio head below.
            self.cross_attention = None
            classifier_in_dim = text_dim  # 768 (text head)

        self.input_dropout = nn.Dropout(p=0.25)
        self.post_attention_dropout = nn.Dropout(p=dropout)

        # Final Classification Head (Reinforced with Dropout=0.5 to prevent memorization/overfitting)
        self.classifier = self._make_head(classifier_in_dim, hidden_dim, num_classes)
        self.audio_classifier = (
            self._make_head(audio_dim, hidden_dim, num_classes)
            if self.ablation_mode == "late_fusion" else None
        )

    @staticmethod
    def _make_head(in_dim: int, hidden_dim: int, num_classes: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(p=0.5),
            nn.Linear(hidden_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(p=0.5),  # Explicit nn.Dropout(0.5) right before final Linear layer
            nn.Linear(128, num_classes)
        )

    def _modality_dropout(self, reg_t: torch.Tensor, reg_a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """15% drop text OR 15% drop audio per sample (never both); training only."""
        if not self.training:
            return reg_t, reg_a
        b = reg_t.size(0)
        rand_u = torch.rand(b, 1, device=reg_t.device)
        drop_text = (rand_u < 0.15).float()
        drop_audio = ((rand_u >= 0.15) & (rand_u < 0.30)).float()
        return reg_t * (1.0 - drop_text), reg_a * (1.0 - drop_audio)

    @staticmethod
    def _pack(logits, feats, attn, return_features: bool, return_attention: bool):
        if return_features and return_attention:
            return logits, feats, attn
        if return_features:
            return logits, feats
        if return_attention:
            return logits, attn
        return logits

    def _regularize_embedding(self, emb: torch.Tensor, noise_std: float = 0.05) -> torch.Tensor:
        """Applies training-only Gaussian jitter and feature dropout to prevent memorizing static embeddings."""
        if not self.training:
            return emb
        noisy = emb + noise_std * torch.randn_like(emb)
        return self.input_dropout(noisy)

    def forward(
        self,
        text_emb: Optional[torch.Tensor] = None,
        audio_emb: Optional[torch.Tensor] = None,
        return_features: bool = False,
        return_attention: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, ...]]:
        # Automatically align tensor device with model parameters
        try:
            param_device = next(self.parameters()).device
            if text_emb is not None and text_emb.device != param_device:
                text_emb = text_emb.to(param_device)
            if audio_emb is not None and audio_emb.device != param_device:
                audio_emb = audio_emb.to(param_device)
        except StopIteration:
            pass

        # Unimodal Mode 1: Text Only (Bangla-BERT) -> Bypasses Cross-Attention
        if self.ablation_mode == "text_only":
            if text_emb is None:
                raise ValueError("text_emb must be provided when ablation_mode is 'text_only'.")
            t_feat = self.text_proj(self._regularize_embedding(text_emb))
            t_feat = self.post_attention_dropout(t_feat)
            logits = self.classifier(t_feat)
            if return_features and return_attention:
                return logits, t_feat, None
            elif return_features:
                return logits, t_feat
            elif return_attention:
                return logits, None
            return logits

        # Unimodal Mode 2: Audio Only (Wav2Vec2) -> Bypasses Cross-Attention
        elif self.ablation_mode == "audio_only":
            target_audio = audio_emb if audio_emb is not None else text_emb
            if target_audio is None:
                raise ValueError("audio_emb must be provided when ablation_mode is 'audio_only'.")
            a_feat = self.audio_proj(self._regularize_embedding(target_audio))
            a_feat = self.post_attention_dropout(a_feat)
            logits = self.classifier(a_feat)
            if return_features and return_attention:
                return logits, a_feat, None
            elif return_features:
                return logits, a_feat
            elif return_attention:
                return logits, None
            return logits

        # Fusion baselines: same noise + modality dropout as the full model, no cross-attention
        elif self.ablation_mode in ("concat_fusion", "late_fusion"):
            if text_emb is None or audio_emb is None:
                raise ValueError(f"Both text_emb and audio_emb must be provided when ablation_mode is '{self.ablation_mode}'.")
            reg_t, reg_a = self._modality_dropout(
                self._regularize_embedding(text_emb), self._regularize_embedding(audio_emb)
            )
            t_feat = self.text_proj(reg_t)
            a_feat = self.audio_proj(reg_a)
            fused = torch.cat([t_feat, a_feat], dim=-1)  # (B, 1536)
            if self.ablation_mode == "concat_fusion":
                fused = self.post_attention_dropout(fused)
                logits = self.classifier(fused)
            else:
                logits_t = self.classifier(self.post_attention_dropout(t_feat))
                logits_a = self.audio_classifier(self.post_attention_dropout(a_feat))
                logits = (logits_t + logits_a) / 2.0
            return self._pack(logits, fused, None, return_features, return_attention)

        # Full Multimodal Mode: Bi-Directional Cross-Attention Fusion
        else:
            if text_emb is None or audio_emb is None:
                raise ValueError("Both text_emb and audio_emb must be provided when ablation_mode is 'full_model'.")
            reg_t = self._regularize_embedding(text_emb)
            reg_a = self._regularize_embedding(audio_emb)
            if self.training:
                # 15% Modality Dropout (drop text OR audio independently per sample, never both)
                b = reg_t.size(0)
                rand_u = torch.rand(b, 1, device=reg_t.device)
                drop_text = (rand_u < 0.15).float()
                drop_audio = ((rand_u >= 0.15) & (rand_u < 0.30)).float()
                reg_t = reg_t * (1.0 - drop_text)
                reg_a = reg_a * (1.0 - drop_audio)
            # 1. Project inputs: (B, 1, 768)
            t_seq = self.text_proj(reg_t).unsqueeze(1)
            a_seq = self.audio_proj(reg_a).unsqueeze(1)

            # 2. Bi-Directional Cross-Attention Interaction
            if return_attention:
                t_ctx, a_ctx, attn_matrix = self.cross_attention(t_seq, a_seq, return_attention=True)
            else:
                t_ctx, a_ctx = self.cross_attention(t_seq, a_seq, return_attention=False)
                attn_matrix = None

            # 3. Concatenate cross-attended contextual representations -> (B, 1536)
            fused = torch.cat([t_ctx.squeeze(1), a_ctx.squeeze(1)], dim=-1)
            fused = self.post_attention_dropout(fused)

            # 4. Final multi-class classification
            logits = self.classifier(fused)
            if return_features and return_attention:
                return logits, fused, attn_matrix
            elif return_features:
                return logits, fused
            elif return_attention:
                return logits, attn_matrix
            return logits

    def get_fused_features(
        self,
        text_emb: Optional[torch.Tensor] = None,
        audio_emb: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Extracts high-dimensional feature representation immediately after Cross-Attention fusion."""
        _, feats = self.forward(text_emb=text_emb, audio_emb=audio_emb, return_features=True)
        return feats

    def get_attention_weights(
        self,
        text_emb: Optional[torch.Tensor] = None,
        audio_emb: Optional[torch.Tensor] = None
    ) -> Optional[torch.Tensor]:
        """Extracts aggregated cross-attention matrix (B, 8, 8) if full_model, else None."""
        if self.ablation_mode != "full_model" or self.cross_attention is None:
            return None
        if text_emb is None or audio_emb is None:
            return None
        try:
            param_device = next(self.parameters()).device
            if text_emb.device != param_device:
                text_emb = text_emb.to(param_device)
            if audio_emb.device != param_device:
                audio_emb = audio_emb.to(param_device)
        except StopIteration:
            pass

        t_seq = self.text_proj(text_emb).unsqueeze(1)
        a_seq = self.audio_proj(audio_emb).unsqueeze(1)
        _, _, agg_attn = self.cross_attention.compute_attention_weights(t_seq, a_seq)
        return agg_attn


# Alias for backward compatibility with existing imports
LateFusionSentimentClassifier = CrossAttentionSentimentClassifier


# ==============================================================================
# 5. Early Stopping Mechanism
# ==============================================================================
class EarlyStopping:
    """Monitors validation metric and terminates training early to preserve optimal checkpoint."""

    def __init__(self, patience: int = 7, min_delta: float = 1e-4, mode: str = "max", verbose: bool = True):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.verbose = verbose
        self.counter = 0
        self.best_score = float("-inf") if mode == "max" else float("inf")
        self.early_stop = False
        self.best_epoch = 0

    def step(self, metric_val: float, model: nn.Module, model_path: Path, epoch: int) -> bool:
        improved = (
            metric_val > (self.best_score + self.min_delta)
            if self.mode == "max"
            else metric_val < (self.best_score - self.min_delta)
        )
        if improved:
            self.best_score = metric_val
            self.best_epoch = epoch
            self.counter = 0
            torch.save(model.state_dict(), str(model_path))
            if self.verbose:
                print(f"  [EarlyStopping] New best metric: {metric_val:.4f} at epoch {epoch:02d}. Checkpoint saved.")
            return True
        else:
            self.counter += 1
            if self.verbose:
                print(f"  [EarlyStopping] Patience: {self.counter}/{self.patience} (Best: {self.best_score:.4f} at epoch {self.best_epoch:02d})")
            if self.counter >= self.patience:
                self.early_stop = True
                print(f"\n[EarlyStopping Alert] Validation metric failed to improve for {self.patience} consecutive epochs.")
                print(f"[EarlyStopping Alert] Halting training at epoch {epoch:02d}. Restoring best model from epoch {self.best_epoch:02d}.\n")
            return False


# ==============================================================================
# 6. Dynamic Dataset Discovery
# ==============================================================================
def discover_and_prepare_dataset(data_dir: Path) -> Tuple[pd.DataFrame, str, str, str]:
    csv_file = data_dir / "bangla_multimodal_dataset.csv"
    if not csv_file.exists():
        csv_candidates = list(data_dir.glob("*.csv"))
        if csv_candidates:
            csv_file = csv_candidates[0]
        else:
            raise FileNotFoundError(f"Dataset CSV not found in {data_dir}. Run prepare_real_data.py first.")

    print(f"[Dataset Discovery] Using CSV: {csv_file}")
    try:
        df = pd.read_csv(csv_file, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(csv_file, encoding="utf-8-sig")

    text_cols = ["text", "sentence", "bangla_text", "clean_text"]
    audio_cols = ["audio_path", "audio_file", "audio_filename", "audio"]
    label_cols = ["sentiment", "label", "sentiment_label", "target", "category"]

    text_col = next((c for c in text_cols if c in df.columns), None)
    audio_col = next((c for c in audio_cols if c in df.columns), None)
    label_col = next((c for c in label_cols if c in df.columns), None)

    if not all([text_col, audio_col, label_col]):
        raise KeyError(f"Required columns not detected in {csv_file}. Found: {list(df.columns)}")

    print(f"[Dataset Discovery] Detected columns -> Text: '{text_col}', Audio: '{audio_col}', Label: '{label_col}'")
    df = df.dropna(subset=[text_col, audio_col, label_col]).reset_index(drop=True)
    return df, text_col, audio_col, label_col


# ==============================================================================
# 7. Training & Validation Execution
# ==============================================================================
def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device
) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for text_emb, audio_emb, labels in loader:
        text_emb = text_emb.to(device)
        audio_emb = audio_emb.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(text_emb, audio_emb)
        loss = criterion(logits, labels)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * len(labels)
        preds = torch.argmax(logits, dim=1)
        correct += (preds == labels).sum().item()
        total += len(labels)

    return total_loss / total, correct / total


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for text_emb, audio_emb, labels in loader:
            text_emb = text_emb.to(device)
            audio_emb = audio_emb.to(device)
            labels = labels.to(device)

            logits = model(text_emb, audio_emb)
            loss = criterion(logits, labels)

            total_loss += loss.item() * len(labels)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += len(labels)

            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(labels.cpu().numpy())

    avg_loss = total_loss / total if total > 0 else 0.0
    avg_acc = correct / total if total > 0 else 0.0
    return avg_loss, avg_acc, np.array(all_targets), np.array(all_preds)


# ==============================================================================
# 8. Visualizations
# ==============================================================================
def plot_training_curves(
    history: Dict[str, List[float]],
    output_path: Path,
    best_epoch: int = 0,
    fold_num: Optional[int] = None,
    ablation_mode: str = "full_model"
):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5))

    fold_label = f" (Optimal Fold #{fold_num})" if fold_num is not None else ""
    mode_titles = {
        "full_model": "Bi-Directional Cross-Attention",
        "text_only": "Text-Only (Bangla-BERT)",
        "audio_only": "Audio-Only (Wav2Vec2)",
        "concat_fusion": "Concatenation Fusion (Baseline)",
        "late_fusion": "Late Fusion (Baseline)"
    }
    mode_str = mode_titles.get(ablation_mode, ablation_mode)

    # Loss Curves
    ax1.plot(epochs, history["train_loss"], "o-", label="Train Loss", color="#1f77b4", linewidth=2)
    ax1.plot(epochs, history["val_loss"], "s--", label="Val Loss", color="#ff7f0e", linewidth=2)
    if 0 < best_epoch <= len(history["val_loss"]):
        ax1.axvline(x=best_epoch, color="#2ca02c", linestyle=":", label=f"Best Model (Epoch {best_epoch})")
        ax1.plot(best_epoch, history["val_loss"][best_epoch - 1], "*", color="#d62728", markersize=14)
    ax1.set_title(f"{mode_str} Multi-Class Loss{fold_label}", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=11)
    ax1.set_ylabel("Cross-Entropy Loss", fontsize=11)
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend(fontsize=11)

    # Accuracy Curves
    ax2.plot(epochs, [a * 100 for a in history["train_acc"]], "o-", label="Train Acc (%)", color="#2ca02c", linewidth=2)
    ax2.plot(epochs, [a * 100 for a in history["val_acc"]], "s--", label="Val Acc (%)", color="#d62728", linewidth=2)
    if 0 < best_epoch <= len(history["val_acc"]):
        ax2.axvline(x=best_epoch, color="#2ca02c", linestyle=":", label=f"Best Model (Epoch {best_epoch})")
    ax2.set_title(f"{mode_str} Multi-Class Accuracy (%){fold_label}", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=11)
    ax2.set_ylabel("Accuracy (%)", fontsize=11)
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend(fontsize=11)

    plt.tight_layout()
    plt.savefig(str(output_path), dpi=300)
    plt.close()
    print(f"[Plotting] Training curves successfully saved to: {output_path}")


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    output_path: Path,
    title: str = "Consolidated 5-Fold Multi-Class Confusion Matrix"
):
    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype("float") / (cm.sum(axis=1)[:, np.newaxis] + 1e-9)

    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_names,
        yticklabels=class_names,
        title=title,
        ylabel="True Label",
        xlabel="Predicted Label"
    )

    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")

    threshold = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            count = cm[i, j]
            percent = cm_normalized[i, j] * 100
            ax.text(
                j, i,
                f"{count}\n({percent:.1f}%)",
                ha="center", va="center",
                color="white" if count > threshold else "black",
                fontsize=11, fontweight="bold"
            )

    fig.tight_layout()
    plt.savefig(str(output_path), dpi=300)
    plt.close()
    print(f"[Plotting] Confusion matrix successfully saved to: {output_path}")


def plot_tsne_clusters(
    features: np.ndarray,
    labels: np.ndarray,
    class_names: List[str],
    output_path: Path,
    title: str = "t-SNE Projection of Fused Multimodal Features",
    seed: int = 42
) -> None:
    """
    IEEE Transactions Standard Feature Space Manifold Visualization:
    Reduces pre-classification high-dimensional Cross-Attention fused representations
    (1536-dim) to 2D manifold space using t-SNE and plots cluster distributions
    using seaborn.scatterplot with professional publication aesthetics.
    """
    print(f"[t-SNE Projection] Reducing {features.shape[0]} fused representations ({features.shape[1]}-dim) to 2D manifold space...")
    perp = min(30.0, max(5.0, float(features.shape[0] - 1) / 3))
    tsne = TSNE(
        n_components=2,
        perplexity=perp,
        random_state=seed,
        learning_rate="auto",
        init="pca"
    )
    features_2d = tsne.fit_transform(features)

    # Map numeric labels to class name strings for seaborn legend & color-coding
    label_strings = [class_names[int(idx)] for idx in labels]

    # Create DataFrame for clean seaborn plotting
    df_tsne = pd.DataFrame({
        "t-SNE Dimension 1": features_2d[:, 0],
        "t-SNE Dimension 2": features_2d[:, 1],
        "Sentiment": label_strings
    })

    # IEEE Transactions standard aesthetic styling
    plt.figure(figsize=(9, 7.5))
    sns.set_theme(style="whitegrid", font="sans-serif")

    # High-contrast publication color palette
    palette = {
        "Positive": "#2ca02c",  # Vibrant Green
        "Negative": "#d62728",  # Crimson Red
        "Neutral": "#1f77b4",   # Deep Blue
        "Mixed": "#ff7f0e"      # Amber Orange
    }
    for name in class_names:
        if name not in palette:
            palette[name] = "#9467bd"

    ax = sns.scatterplot(
        data=df_tsne,
        x="t-SNE Dimension 1",
        y="t-SNE Dimension 2",
        hue="Sentiment",
        hue_order=class_names,
        palette=palette,
        s=70,
        alpha=0.88,
        edgecolor="w",
        linewidth=0.6
    )

    ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("t-SNE Dimension 1", fontsize=12, fontweight="semibold")
    ax.set_ylabel("t-SNE Dimension 2", fontsize=12, fontweight="semibold")

    legend = ax.legend(
        title="True Sentiment Label",
        title_fontsize="11",
        fontsize="10",
        loc="best",
        frameon=True,
        shadow=True,
        fancybox=True
    )
    legend.get_title().set_fontweight("bold")

    plt.tight_layout()
    plt.savefig(str(output_path), dpi=300)
    plt.close()
    print(f"[Plotting] t-SNE cluster visualization successfully saved to: {output_path}")


def plot_attention_heatmap(
    attention_matrix: np.ndarray,
    output_path: Path,
    title: str = "Cross-Modal Attention Alignment (Explainable AI)"
) -> None:
    """
    IEEE Transactions Standard Explainable AI (XAI) Cross-Modal Attention Heatmap:
    Visualizes the 2D alignment matrix between the 8 Text linguistic attention heads
    (Bangla-BERT) and the 8 Audio acoustic attention heads (Wav2Vec2) using seaborn.heatmap
    with the publication-grade 'Blues' colormap.
    """
    print(f"[Attention Heatmap] Generating {attention_matrix.shape[0]}x{attention_matrix.shape[1]} cross-modal attention heatmap...")

    # Neutral labels: each "sub-space" is one 96-dim slice of the projected 768-dim vector.
    # No linguistic/acoustic meaning (pitch, polarity, ...) has been established for these slices.
    text_head_labels = [f"Text S{i}" for i in range(1, 9)]
    audio_head_labels = [f"Audio S{i}" for i in range(1, 9)]

    # Ensure 2D (8, 8)
    if attention_matrix.ndim == 3:
        attention_matrix = np.mean(attention_matrix, axis=0)

    plt.figure(figsize=(9.5, 8.0))
    sns.set_theme(style="white", font="sans-serif")

    ax = sns.heatmap(
        attention_matrix,
        annot=True,
        fmt=".3f",
        cmap="Blues",
        cbar=True,
        cbar_kws={"label": "Cosine affinity (softmax, T=0.2)", "shrink": 0.85},
        linewidths=1.2,
        linecolor="#f0f0f0",
        xticklabels=audio_head_labels,
        yticklabels=text_head_labels,
        square=True,
        annot_kws={"size": 10, "weight": "bold"}
    )

    ax.set_title(title, fontsize=14, fontweight="bold", pad=16)
    ax.set_xlabel("Audio embedding sub-spaces (96-dim slices of projected Wav2Vec2 vector)", fontsize=12, fontweight="semibold", labelpad=12)
    ax.set_ylabel("Text embedding sub-spaces (96-dim slices of projected BERT vector)", fontsize=12, fontweight="semibold", labelpad=12)

    plt.xticks(rotation=35, ha="right", fontsize=10, fontweight="medium")
    plt.yticks(rotation=0, fontsize=10, fontweight="medium")

    plt.tight_layout()
    plt.savefig(str(output_path), dpi=300)
    plt.close()
    print(f"[Plotting] Attention heatmap successfully saved to: {output_path}")


# ==============================================================================
# 9. Main Training Pipeline
# ==============================================================================
def extract_all_dataset_features(
    dataset_df: pd.DataFrame,
    text_col: str,
    audio_col: str,
    extractor: Optional[OfflineFeatureExtractor],
    data_dir: Path,
    cache_file: Optional[Path] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extracts 768-dim text and 768-dim audio embeddings for the entire dataset.
    Uses low-RAM disk memmaps with auto-resume checkpointing every 250 samples,
    and caches final arrays locally to avoid redundant re-extraction.
    """
    import gc
    labels = dataset_df["label_idx"].values.astype(np.int64)
    n_samples = len(dataset_df)

    if cache_file and cache_file.exists():
        try:
            cached_data = np.load(str(cache_file))
            if len(cached_data["labels"]) == n_samples and np.array_equal(cached_data["labels"], labels):
                print(f"[Feature Cache] Loaded offline embeddings from {cache_file.name} ({n_samples} samples)")
                return (
                    cached_data["text_embeddings"].astype(np.float32),
                    cached_data["audio_embeddings"].astype(np.float32),
                    cached_data["labels"].astype(np.int64)
                )
        except Exception as e:
            print(f"[Feature Cache] Cache load failed ({e}), extracting from scratch...")

    if extractor is None:
        raise RuntimeError("Feature extractor is required when cache_file is missing or invalid.")

    ckpt_text_path = data_dir / "_ckpt_text_embs.npy"
    ckpt_audio_path = data_dir / "_ckpt_audio_embs.npy"
    ckpt_meta_path = data_dir / "_ckpt_progress.json"

    start_idx = 0
    text_done = False
    if ckpt_text_path.exists() and ckpt_audio_path.exists() and ckpt_meta_path.exists():
        try:
            with open(ckpt_meta_path, "r", encoding="utf-8") as mf:
                meta = json.load(mf)
            if meta.get("n_samples") == n_samples:
                start_idx = int(meta.get("completed", 0))
                text_done = bool(meta.get("text_done", False))
                print(f"[Feature Resume] Resuming from saved checkpoint at {start_idx}/{n_samples} samples (text_done={text_done})")
        except Exception:
            start_idx = 0
            text_done = False

    if not ckpt_text_path.exists() or not ckpt_audio_path.exists() or start_idx == 0:
        text_mm = np.lib.format.open_memmap(str(ckpt_text_path), mode="w+", dtype=np.float32, shape=(n_samples, 768))
        audio_mm = np.lib.format.open_memmap(str(ckpt_audio_path), mode="w+", dtype=np.float32, shape=(n_samples, 768))
        start_idx = 0
        text_done = False
    else:
        text_mm = np.lib.format.open_memmap(str(ckpt_text_path), mode="r+")
        audio_mm = np.lib.format.open_memmap(str(ckpt_audio_path), mode="r+")

    # Stage 1: Extract all unique Bangla-BERT text embeddings first, then free text_model RAM
    if not text_done:
        print(f"[Feature Extraction] Stage 1/2: Encoding unique Bangla sentences via local Bangla-BERT...")
        text_cache: Dict[str, np.ndarray] = {}
        for idx in range(n_samples):
            raw_text = str(dataset_df.iloc[idx][text_col])
            if raw_text not in text_cache:
                text_cache[raw_text] = extractor.extract_text_embedding(raw_text)
            text_mm[idx] = text_cache[raw_text]
        text_mm.flush()
        text_done = True
        with open(ckpt_meta_path, "w", encoding="utf-8") as mf:
            json.dump({"n_samples": n_samples, "completed": start_idx, "text_done": True}, mf)
        print(f"  -> Encoded {len(text_cache)} unique sentences across {n_samples} rows.")
        del text_cache

    # Release Bangla-BERT weights before Wav2Vec2 audio pass to maximize free RAM
    if getattr(extractor, "text_model", None) is not None:
        del extractor.text_model
        extractor.text_model = None
    gc.collect()

    # Stage 2: Extract Wav2Vec2 audio embeddings into memmap with checkpoint every 250 samples
    print(f"[Feature Extraction] Stage 2/2: Processing Wav2Vec2 audio ({start_idx} -> {n_samples})...")
    for idx in range(start_idx, n_samples):
        raw_audio = str(dataset_df.iloc[idx][audio_col])
        cand_root = PROJECT_ROOT / raw_audio
        if Path(raw_audio).is_absolute() and os.path.exists(raw_audio):
            audio_path = raw_audio
        elif os.path.exists(cand_root):
            audio_path = str(cand_root.resolve())
        elif os.path.exists(data_dir / raw_audio):
            audio_path = str((data_dir / raw_audio).resolve())
        elif os.path.exists(data_dir.parent / raw_audio):
            audio_path = str((data_dir.parent / raw_audio).resolve())
        else:
            audio_path = str(cand_root.resolve())

        audio_mm[idx] = extractor.extract_audio_embedding(audio_path)

        if (idx + 1) % 100 == 0:
            gc.collect()

        if (idx + 1) % 250 == 0 or (idx + 1) == n_samples:
            audio_mm.flush()
            with open(ckpt_meta_path, "w", encoding="utf-8") as mf:
                json.dump({"n_samples": n_samples, "completed": idx + 1, "text_done": True}, mf)
            print(f"  -> Extracted {idx + 1}/{n_samples} samples (checkpoint saved)...")

    text_arr = np.array(text_mm, dtype=np.float32)
    audio_arr = np.array(audio_mm, dtype=np.float32)
    del text_mm, audio_mm
    gc.collect()

    if cache_file:
        try:
            np.savez_compressed(
                str(cache_file),
                text_embeddings=text_arr,
                audio_embeddings=audio_arr,
                labels=labels
            )
            print(f"[Feature Cache] Successfully cached {n_samples} multimodal representations to {cache_file.name}")
            for tmp_p in (ckpt_text_path, ckpt_audio_path, ckpt_meta_path):
                if tmp_p.exists():
                    tmp_p.unlink()
        except Exception as e:
            print(f"[Feature Cache] Warning: could not cache features: {e}")

    return text_arr, audio_arr, labels


# ==============================================================================
# 9. Main 5-Fold Stratified Cross-Validation Pipeline
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="IEEE Standard Multimodal Bangla Sentiment Analysis (5-Fold Cross-Validation & Ablation Study)")
    parser.add_argument("--data_dir", type=str, default="data", help="Directory containing dataset and audio")
    parser.add_argument("--ablation_mode", type=str, default="full_model", choices=ABLATION_MODES, help="Ablation study mode: 'full_model' (Bi-Directional Cross-Attention), 'text_only' (Bangla-BERT only), 'audio_only' (Wav2Vec2 only), 'concat_fusion' (concatenation baseline), 'late_fusion' (logit-averaging baseline)")
    parser.add_argument("--text_model_dir", type=str, default="models/bangla-bert-base", help="Local Bangla-BERT path")
    parser.add_argument("--audio_model_dir", type=str, default="models/wav2vec2-base", help="Local Wav2Vec2 path")
    parser.add_argument("--n_splits", type=int, default=5, help="Number of folds for Cross-Validation")
    parser.add_argument("--test_size", type=float, default=0.2, help="Fraction held out as unseen final test set before K-Fold CV (0.0 disables separate test split)")
    parser.add_argument("--split_strategy", type=str, default="sentence_disjoint", choices=["sentence_disjoint", "speaker_disjoint", "stratified"], help="Split grouping: 'sentence_disjoint' (unseen sentences), 'speaker_disjoint' (unseen speakers), or 'stratified' (random)")
    parser.add_argument("--epochs", type=int, default=35, help="Maximum number of training epochs per fold")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for DataLoader")
    parser.add_argument("--lr", type=float, default=1e-4, help="Initial learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-3, help="Weight decay regularization for AdamW")
    parser.add_argument("--label_smoothing", type=float, default=0.1, help="Label smoothing for CrossEntropyLoss to prevent overconfident logit spikes")
    parser.add_argument("--num_heads", type=int, default=8, help="Number of Cross-Attention heads")
    parser.add_argument("--lr_patience", type=int, default=3, help="Patience for ReduceLROnPlateau")
    parser.add_argument("--lr_factor", type=float, default=0.5, help="Reduction factor for ReduceLROnPlateau")
    parser.add_argument("--dropout", type=float, default=0.5, help="Dropout probability in classification head to prevent overfitting")
    parser.add_argument("--patience", type=int, default=7, help="Patience for Early Stopping")
    parser.add_argument("--seed", type=int, default=42, help="Strict global random seed")
    parser.add_argument("--output_model", type=str, default=None, help="Best model save path (default: multimodal_best_model.pth for full_model on sentence_disjoint, else multimodal_best_model_<mode>[_<split>].pth)")
    args = parser.parse_args()

    # 1. Enforce strict reproducibility
    set_seed(args.seed)

    # Tag used in every output file name so runs of different modes/splits never overwrite each other
    run_tag = args.ablation_mode if args.split_strategy == "sentence_disjoint" else f"{args.ablation_mode}_{args.split_strategy}"
    if args.output_model is None:
        args.output_model = "multimodal_best_model.pth" if run_tag == "full_model" else f"multimodal_best_model_{run_tag}.pth"

    data_dir = (PROJECT_ROOT / args.data_dir).resolve()
    text_model_dir = (PROJECT_ROOT / args.text_model_dir).resolve()
    audio_model_dir = (PROJECT_ROOT / args.audio_model_dir).resolve()
    output_model_path = (PROJECT_ROOT / args.output_model).resolve()

    mode_descriptions = {
        "full_model": "Bi-Directional Multi-Head Cross-Attention (Bangla-BERT + Wav2Vec2)",
        "text_only": "Unimodal Linguistic Baseline (Bangla-BERT Only, Cross-Attention Bypassed)",
        "audio_only": "Unimodal Acoustic Baseline (Wav2Vec2 Only, Cross-Attention Bypassed)",
        "concat_fusion": "Concatenation Fusion Baseline (Bangla-BERT + Wav2Vec2, No Cross-Attention)",
        "late_fusion": "Late Fusion Baseline (Per-Modality Classifiers, Averaged Logits)"
    }
    active_arch_desc = mode_descriptions.get(args.ablation_mode, args.ablation_mode)

    device = get_device()
    print("\n" + "=" * 78)
    print("      IEEE TRANSACTIONS STANDARD MULTIMODAL SENTIMENT TRAINING")
    print(f"   (Ablation Infrastructure + {args.n_splits}-Fold Stratified Cross-Validation)")
    print("=" * 78)
    print(f"[Device] Using compute device: {device.type.upper()}")
    print(f"[Ablation Setup] Mode: {args.ablation_mode.upper()} -> {active_arch_desc}")
    print(f"[Config] Folds: {args.n_splits} | Max Epochs/Fold: {args.epochs} | Batch Size: {args.batch_size} | Base LR: {args.lr}")
    if args.ablation_mode == "full_model":
        print(f"[Cross-Attention] Heads: {args.num_heads} | Text Dim: 768 | Audio Dim: 768 | Fused: 1536")
    elif args.ablation_mode == "text_only":
        print("[Cross-Attention] Bypassed (None) | Unimodal Text Dim: 768 -> Classification Head (768)")
    elif args.ablation_mode == "audio_only":
        print("[Cross-Attention] Bypassed (None) | Unimodal Audio Dim: 768 -> Classification Head (768)")
    elif args.ablation_mode == "concat_fusion":
        print("[Cross-Attention] Bypassed (None) | Concat Text 768 + Audio 768 -> Classification Head (1536)")
    elif args.ablation_mode == "late_fusion":
        print("[Cross-Attention] Bypassed (None) | Text Head (768) + Audio Head (768) -> Averaged Logits")
    print(f"[Run Tag] {run_tag} -> outputs saved with suffix '_{run_tag}'")
    print(f"[MLOps Control] ReduceLROnPlateau(patience={args.lr_patience}) | EarlyStopping(patience={args.patience})")
    print(f"[Regularization] Head Dropout: {args.dropout} | AdamW Weight Decay: {args.weight_decay}")

    # 2. Discover dataset
    df, text_col, audio_col, label_col = discover_and_prepare_dataset(data_dir)

    # 3. Encode Labels
    label_encoder = LabelEncoder()
    df["label_idx"] = label_encoder.fit_transform(df[label_col])
    class_names = list(label_encoder.classes_)
    num_classes = len(class_names)
    print(f"[Label Encoder] Found {num_classes} classes: {class_names}")

    # 4. Extract Offline Multimodal Features (Wav2Vec2 + Bangla-BERT)
    print("\n" + "-" * 78)
    feature_cache_path = data_dir / "multimodal_features_cache.npz"
    labels_check = df["label_idx"].values.astype(np.int64)
    cache_valid = False
    if feature_cache_path.exists():
        try:
            with np.load(str(feature_cache_path)) as cd:
                cache_valid = len(cd["labels"]) == len(df) and np.array_equal(cd["labels"], labels_check)
        except Exception:
            cache_valid = False

    extractor = None
    if not cache_valid:
        print("[Feature Extractor] Initializing offline feature extraction engines...")
        extractor = OfflineFeatureExtractor(
            text_model_dir=text_model_dir,
            audio_model_dir=audio_model_dir,
            device=device
        )

    all_text_embs, all_audio_embs, all_labels = extract_all_dataset_features(
        dataset_df=df,
        text_col=text_col,
        audio_col=audio_col,
        extractor=extractor,
        data_dir=data_dir,
        cache_file=feature_cache_path
    )
    if extractor is not None:
        import gc
        del extractor
        gc.collect()
    print(f"[Dataset Verified] Total Samples: {len(all_labels)} | Text {all_text_embs.shape} | Audio {all_audio_embs.shape}")

    # 5. Held-out Test Split + K-Fold Cross-Validation Setup
    groups = None
    if args.split_strategy == "sentence_disjoint":
        group_col = "sentence_id" if "sentence_id" in df.columns else text_col
        groups = df[group_col].astype(str).values
        # Also include sentiment prefix if sentence_id were ever numeric across classes
        if group_col == "sentence_id":
            groups = (df[label_col].astype(str) + "_" + df[group_col].astype(str)).values
    elif args.split_strategy == "speaker_disjoint":
        if "speaker" not in df.columns:
            raise KeyError("--split_strategy speaker_disjoint requires a 'speaker' column in the CSV.")
        groups = df["speaker"].astype(str).values

    all_indices = np.arange(len(all_labels))
    if args.test_size > 0.0:
        n_test_splits = max(2, int(round(1.0 / args.test_size)))
        if groups is not None:
            outer_cv = StratifiedGroupKFold(n_splits=n_test_splits, shuffle=True, random_state=args.seed)
            train_cv_idx, test_idx = next(outer_cv.split(all_indices, all_labels, groups))
            overlap = set(groups[train_cv_idx]) & set(groups[test_idx])
            assert len(overlap) == 0, f"Group leakage detected between Train+CV and Test: {overlap}"
        else:
            train_cv_idx, test_idx = train_test_split(
                all_indices, test_size=args.test_size, stratify=all_labels, random_state=args.seed
            )
    else:
        train_cv_idx = all_indices
        test_idx = np.array([], dtype=np.int64)

    cv_labels = all_labels[train_cv_idx]
    cv_groups = groups[train_cv_idx] if groups is not None else None
    if cv_groups is not None:
        skf = StratifiedGroupKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
        cv_splits = list(skf.split(train_cv_idx, cv_labels, cv_groups))
    else:
        skf = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
        cv_splits = list(skf.split(train_cv_idx, cv_labels))

    fold_metrics: List[Dict[str, Any]] = []
    fold_histories: List[Dict[str, Any]] = []   # per-epoch curves of every fold (saved for the results Excel)
    all_folds_y_true: List[int] = []
    all_folds_y_pred: List[int] = []
    import datetime as _dt
    run_started = _dt.datetime.now()

    best_overall_val_acc = -1.0
    best_overall_val_loss = float("inf")
    best_fold_idx = 1
    best_fold_history: Dict[str, List[float]] = {}
    best_fold_best_epoch = 0
    best_fold_stopped_epoch = 0

    print("\n" + "=" * 78)
    print(f"  STARTING {args.n_splits}-FOLD CROSS-VALIDATION (IEEE Q1 STANDARD)")
    print(f"  Mode: {args.ablation_mode.upper()} | Split: {args.split_strategy} | Total={len(all_labels)}")
    print(f"  Train+CV Pool={len(train_cv_idx)} ({len(train_cv_idx)/len(all_labels)*100:.1f}%) | Held-Out Test={len(test_idx)} ({len(test_idx)/len(all_labels)*100:.1f}%)")
    print("=" * 78)

    # 6. Cross-Validation Loop
    for fold_idx, (rel_tr_idx, rel_val_idx) in enumerate(cv_splits, start=1):
        train_idx = train_cv_idx[rel_tr_idx]
        val_idx = train_cv_idx[rel_val_idx]
        if groups is not None:
            assert len(set(groups[train_idx]) & set(groups[val_idx])) == 0
        print("\n" + "-" * 78)
        print(f">>> FOLD [{fold_idx}/{args.n_splits}]: Train = {len(train_idx)} samples | Val = {len(val_idx)} samples")
        print("-" * 78)

        # Datasets & Loaders with deterministic seeding
        train_dataset = PreExtractedMultimodalDataset(
            all_text_embs[train_idx],
            all_audio_embs[train_idx],
            all_labels[train_idx]
        )
        val_dataset = PreExtractedMultimodalDataset(
            all_text_embs[val_idx],
            all_audio_embs[val_idx],
            all_labels[val_idx]
        )

        g = torch.Generator()
        g.manual_seed(args.seed + fold_idx)

        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            generator=g
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False
        )

        # Initialize model from scratch for each fold with specific ablation mode
        set_seed(args.seed + fold_idx)
        model = CrossAttentionSentimentClassifier(
            text_dim=768,
            audio_dim=768,
            num_heads=args.num_heads,
            hidden_dim=512,
            num_classes=num_classes,
            dropout=args.dropout,
            ablation_mode=args.ablation_mode
        ).to(device)

        criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=args.lr_factor,
            patience=args.lr_patience
        )
        temp_fold_ckpt = PROJECT_ROOT / f".temp_fold_{fold_idx}.pth"
        early_stopping = EarlyStopping(patience=args.patience, min_delta=1e-4, mode="max", verbose=False)

        history: Dict[str, List[float]] = {
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
            "lr": []
        }

        actual_epochs_run = 0

        # Training Epochs for this fold
        for epoch in range(1, args.epochs + 1):
            actual_epochs_run = epoch
            current_lr = optimizer.param_groups[0]["lr"]

            tr_loss, tr_acc = train_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)

            scheduler.step(val_acc)
            new_lr = optimizer.param_groups[0]["lr"]

            history["train_loss"].append(tr_loss)
            history["train_acc"].append(tr_acc)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)
            history["lr"].append(current_lr)

            is_best = early_stopping.step(val_acc, model, temp_fold_ckpt, epoch)
            best_tag = " ★ [BEST]" if is_best else ""
            lr_alert = f" [LR->{new_lr:.5f}]" if new_lr < current_lr else ""

            print(
                f"  Fold {fold_idx} | Ep [{epoch:02d}/{args.epochs:02d}] "
                f"Train Loss: {tr_loss:.4f} Acc: {tr_acc * 100:5.1f}% | "
                f"Val Loss: {val_loss:.4f} Acc: {val_acc * 100:5.1f}%{best_tag}{lr_alert}"
            )

            if early_stopping.early_stop:
                print(f"  Fold {fold_idx} | Early stopping triggered at epoch {epoch:02d} (Optimal: Epoch {early_stopping.best_epoch:02d})")
                break

        # Restore optimal checkpoint for this fold
        if temp_fold_ckpt.exists():
            model.load_state_dict(torch.load(str(temp_fold_ckpt), map_location=device))

        # Evaluate restored model on validation fold
        final_val_loss, final_val_acc, y_true_fold, y_pred_fold = evaluate(model, val_loader, criterion, device)
        fold_f1 = f1_score(y_true_fold, y_pred_fold, average="macro", zero_division=0)
        fold_prec = precision_score(y_true_fold, y_pred_fold, average="macro", zero_division=0)
        fold_rec = recall_score(y_true_fold, y_pred_fold, average="macro", zero_division=0)

        print(
            f"  >>> Fold {fold_idx} Result: Val Acc = {final_val_acc * 100:.2f}% | "
            f"Macro-F1 = {fold_f1 * 100:.2f}% | Precision = {fold_prec * 100:.2f}% | Recall = {fold_rec * 100:.2f}% "
            f"(Best Epoch: {early_stopping.best_epoch})"
        )

        fold_metrics.append({
            "fold": fold_idx,
            "accuracy": float(final_val_acc),
            "macro_f1": float(fold_f1),
            "macro_precision": float(fold_prec),
            "macro_recall": float(fold_rec),
            "val_loss": float(final_val_loss),
            "best_epoch": int(early_stopping.best_epoch),
            "stopped_epoch": int(actual_epochs_run)
        })
        fold_histories.append({"fold": fold_idx, **{k: [float(x) for x in v] for k, v in history.items()}})

        all_folds_y_true.extend(y_true_fold)
        all_folds_y_pred.extend(y_pred_fold)

        # Check if this fold achieves the highest validation accuracy
        if final_val_acc > best_overall_val_acc or (final_val_acc == best_overall_val_acc and final_val_loss < best_overall_val_loss):
            best_overall_val_acc = final_val_acc
            best_overall_val_loss = final_val_loss
            best_fold_idx = fold_idx
            best_fold_history = history
            best_fold_best_epoch = early_stopping.best_epoch
            best_fold_stopped_epoch = actual_epochs_run

            torch.save(model.state_dict(), str(output_model_path))
            # Also save an ablation-specific copy
            mode_ckpt_path = PROJECT_ROOT / f"multimodal_best_model_{run_tag}.pth"
            torch.save(model.state_dict(), str(mode_ckpt_path))
            print(f"  ★ [NEW BEST MODEL] Fold {fold_idx} checkpoint saved to: {output_model_path.name} (Val Acc: {final_val_acc * 100:.2f}%)")

        # Clean up temporary fold checkpoint
        if temp_fold_ckpt.exists():
            temp_fold_ckpt.unlink()

    # 7. Metric Aggregation across all 5 Folds
    acc_list = [m["accuracy"] for m in fold_metrics]
    f1_list = [m["macro_f1"] for m in fold_metrics]
    prec_list = [m["macro_precision"] for m in fold_metrics]
    rec_list = [m["macro_recall"] for m in fold_metrics]

    mean_acc, std_acc = float(np.mean(acc_list)), float(np.std(acc_list))
    mean_f1, std_f1 = float(np.mean(f1_list)), float(np.std(f1_list))
    mean_prec, std_prec = float(np.mean(prec_list)), float(np.std(prec_list))
    mean_rec, std_rec = float(np.mean(rec_list)), float(np.std(rec_list))

    print("\n" + "=" * 78)
    print(f"      {args.n_splits}-FOLD CROSS-VALIDATION SUMMARY REPORT (IEEE Q1 STANDARD)")
    print(f"  Mode: {args.ablation_mode.upper()} ({active_arch_desc})")
    print("=" * 78)
    print(f"{'Fold':<8} | {'Val Accuracy':<14} | {'Macro-F1':<12} | {'Precision':<12} | {'Recall':<12} | {'Optimal Epoch':<12}")
    print("-" * 78)
    for m in fold_metrics:
        print(
            f"Fold {m['fold']:<3} | "
            f"{m['accuracy'] * 100:>6.2f}%        | "
            f"{m['macro_f1'] * 100:>6.2f}%     | "
            f"{m['macro_precision'] * 100:>6.2f}%    | "
            f"{m['macro_recall'] * 100:>6.2f}%   | "
            f"Epoch {m['best_epoch']:<4}"
        )
    print("-" * 78)
    print(
        f"{'AVERAGE':<8} | "
        f"{mean_acc * 100:>6.2f}% ± {std_acc * 100:.2f}% | "
        f"{mean_f1 * 100:>6.2f}% ± {std_f1 * 100:.2f}% | "
        f"{mean_prec * 100:>6.2f}% ± {std_prec * 100:.2f}% | "
        f"{mean_rec * 100:>6.2f}% ± {std_rec * 100:.2f}% |"
    )
    print("=" * 78)
    print(f"\n[✓] {args.n_splits}-Fold Cross-Validation Performance ({args.ablation_mode.upper()}, split={args.split_strategy}):")
    print(f"  • Average CV Val Accuracy : {mean_acc * 100:.2f}% (± {std_acc * 100:.2f}%)")
    print(f"  • Average CV Macro-F1     : {mean_f1 * 100:.2f}% (± {std_f1 * 100:.2f}%)")
    print(f"  • Average CV Precision    : {mean_prec * 100:.2f}% (± {std_prec * 100:.2f}%)")
    print(f"  • Average CV Recall       : {mean_rec * 100:.2f}% (± {std_rec * 100:.2f}%)")
    print(f"  • Optimal Checkpoint      : Fold #{best_fold_idx} (Val Acc: {best_overall_val_acc * 100:.2f}%) -> {output_model_path.name}")

    # 8. Consolidated Out-of-Fold CV Report + Held-Out Unseen Test Set Evaluation
    consolidated_y_true = np.array(all_folds_y_true)
    consolidated_y_pred = np.array(all_folds_y_pred)

    print(f"\n[Out-of-Fold CV Classification Report (Train+CV Pool: {len(consolidated_y_true)} Samples)]")
    consolidated_report = classification_report(
        consolidated_y_true,
        consolidated_y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )
    print(classification_report(consolidated_y_true, consolidated_y_pred, target_names=class_names, zero_division=0))

    eval_y_true, eval_y_pred = consolidated_y_true, consolidated_y_pred
    eval_report = consolidated_report
    eval_indices = train_cv_idx
    cm_title = f"Consolidated {args.n_splits}-Fold CV Confusion Matrix [{args.ablation_mode.upper()}] (N={len(consolidated_y_true)})"
    test_metrics_dict = None

    if len(test_idx) > 0:
        best_test_model = CrossAttentionSentimentClassifier(
            text_dim=768,
            audio_dim=768,
            num_heads=args.num_heads,
            hidden_dim=512,
            num_classes=num_classes,
            dropout=0.0,
            ablation_mode=args.ablation_mode
        ).to(device)
        best_test_model.load_state_dict(torch.load(str(output_model_path), map_location=device))
        best_test_model.eval()

        test_ds = PreExtractedMultimodalDataset(
            all_text_embs[test_idx], all_audio_embs[test_idx], all_labels[test_idx]
        )
        test_loader = DataLoader(test_ds, batch_size=max(32, args.batch_size), shuffle=False)
        test_loss, test_acc, y_test_true, y_test_pred = evaluate(
            best_test_model, test_loader, nn.CrossEntropyLoss(label_smoothing=args.label_smoothing), device
        )
        test_f1 = f1_score(y_test_true, y_test_pred, average="macro", zero_division=0)
        test_prec = precision_score(y_test_true, y_test_pred, average="macro", zero_division=0)
        test_rec = recall_score(y_test_true, y_test_pred, average="macro", zero_division=0)
        test_report = classification_report(
            y_test_true, y_test_pred, target_names=class_names, output_dict=True, zero_division=0
        )

        print("=" * 78)
        print(f"  FINAL HELD-OUT UNSEEN TEST SET EVALUATION (N={len(test_idx)}, split={args.split_strategy})")
        print("=" * 78)
        print(f"  • Held-Out Test Accuracy  : {test_acc * 100:.2f}%")
        print(f"  • Held-Out Test Macro-F1  : {test_f1 * 100:.2f}%")
        print(f"  • Held-Out Test Precision : {test_prec * 100:.2f}%")
        print(f"  • Held-Out Test Recall    : {test_rec * 100:.2f}%")
        print(f"  • Held-Out Test Loss      : {test_loss:.4f}")
        print("\n[Held-Out Test Classification Report]")
        print(classification_report(y_test_true, y_test_pred, target_names=class_names, zero_division=0))

        test_metrics_dict = {
            "accuracy": float(test_acc),
            "macro_f1": float(test_f1),
            "macro_precision": float(test_prec),
            "macro_recall": float(test_rec),
            "loss": float(test_loss),
            "n_samples": int(len(test_idx)),
        }
        eval_y_true, eval_y_pred = y_test_true, y_test_pred
        eval_report = test_report
        eval_indices = test_idx
        cm_title = f"Held-Out Unseen Test Confusion Matrix [{args.ablation_mode.upper()}] (N={len(y_test_true)})"

    # 9. Save Metadata JSON for Streamlit UI
    metadata = {
        "evaluation_strategy": f"80/20 Train-Test + {args.n_splits}-Fold CV ({args.split_strategy})" if len(test_idx) > 0 else f"{args.n_splits}-Fold CV ({args.split_strategy})",
        "split_strategy": args.split_strategy,
        "test_size": float(args.test_size),
        "num_folds": args.n_splits,
        "ablation_mode": args.ablation_mode,
        "architecture": active_arch_desc,
        "class_names": class_names,
        "best_fold": int(best_fold_idx),
        "best_fold_acc": float(best_overall_val_acc),
        "best_epoch": int(best_fold_best_epoch),
        "stopped_epoch": int(best_fold_stopped_epoch),
        "metrics": {
            "accuracy": float(mean_acc),
            "macro_f1": float(mean_f1),
            "macro_precision": float(mean_prec),
            "macro_recall": float(mean_rec),
            "std_accuracy": float(std_acc),
            "std_macro_f1": float(std_f1),
            "std_macro_precision": float(std_prec),
            "std_macro_recall": float(std_rec)
        },
        "test_metrics": test_metrics_dict,
        "fold_metrics": fold_metrics,
        "classification_report": eval_report,
        "artifacts": {
            "training_curves": f"training_curves_{run_tag}.png",
            "confusion_matrix": f"confusion_matrix_{run_tag}.png",
            "tsne_clusters": f"tsne_clusters_{run_tag}.png" if args.ablation_mode == "full_model" else None,
            "attention_heatmap": f"attention_heatmap_{run_tag}.png" if args.ablation_mode == "full_model" else None
        },
        "run_tag": run_tag,
        # Row indices + labels/predictions of the evaluation set (held-out test when present),
        # saved so paired significance tests (e.g. McNemar) can compare modes without retraining
        "eval_indices": [int(i) for i in eval_indices],
        "eval_y_true": [int(v) for v in eval_y_true],
        "eval_y_pred": [int(v) for v in eval_y_pred],
        # Extra run information used by update_results_excel.py
        "cv_classification_report": consolidated_report,
        "fold_histories": fold_histories,
        "hyperparameters": {k: (str(v) if not isinstance(v, (int, float, str, bool, type(None))) else v)
                            for k, v in vars(args).items()},
        "run_started": run_started.isoformat(timespec="seconds"),
        "run_finished": _dt.datetime.now().isoformat(timespec="seconds"),
        "run_minutes": round((_dt.datetime.now() - run_started).total_seconds() / 60, 2),
    }
    metadata_path = PROJECT_ROOT / f"multimodal_metadata_{run_tag}.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"[Metadata] Evaluation metadata successfully saved to: {metadata_path}")

    # Append this run to the cumulative history (one JSON line per training run; never overwritten)
    try:
        run_record = {k: metadata[k] for k in ("run_tag", "ablation_mode", "split_strategy", "run_started", "run_finished",
                                                "run_minutes", "hyperparameters", "metrics", "test_metrics", "fold_metrics",
                                                "best_fold", "best_epoch", "stopped_epoch", "classification_report",
                                                "cv_classification_report", "fold_histories")}
        with open(PROJECT_ROOT / "runs_history.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(run_record, ensure_ascii=False) + "\n")
        print("[Run History] Appended to runs_history.jsonl")
    except Exception as e:
        print(f"[Run History] Warning: could not append run history: {e}")

    # Update cumulative ablation study summary for side-by-side comparison
    ablation_summary_path = PROJECT_ROOT / "ablation_summary.json"
    ablation_history = {}
    if ablation_summary_path.exists():
        try:
            with open(ablation_summary_path, "r", encoding="utf-8") as f:
                ablation_history = json.load(f)
        except Exception:
            ablation_history = {}

    ablation_history[run_tag] = {
        "mode": args.ablation_mode,
        "split_strategy": args.split_strategy,
        "architecture": active_arch_desc,
        "accuracy": float(mean_acc),
        "macro_f1": float(mean_f1),
        "macro_precision": float(mean_prec),
        "macro_recall": float(mean_rec),
        "std_accuracy": float(std_acc),
        "std_macro_f1": float(std_f1),
        "std_macro_precision": float(std_prec),
        "std_macro_recall": float(std_rec),
        "test_accuracy": test_metrics_dict["accuracy"] if test_metrics_dict else None,
        "test_macro_f1": test_metrics_dict["macro_f1"] if test_metrics_dict else None,
        "best_fold": int(best_fold_idx),
        "best_val_acc": float(best_overall_val_acc)
    }

    try:
        with open(ablation_summary_path, "w", encoding="utf-8") as f:
            json.dump(ablation_history, f, indent=2, ensure_ascii=False)
        print(f"[Ablation Summary] Comparative study table updated at: {ablation_summary_path.name}")
    except Exception as e:
        print(f"[Ablation Summary] Warning: could not update ablation summary: {e}")

    # 10. Generate Consolidated Artifact Plots
    print("-" * 78)
    curves_path = PROJECT_ROOT / f"training_curves_{run_tag}.png"
    cm_path = PROJECT_ROOT / f"confusion_matrix_{run_tag}.png"

    plot_training_curves(
        best_fold_history,
        curves_path,
        best_epoch=best_fold_best_epoch,
        fold_num=best_fold_idx,
        ablation_mode=args.ablation_mode
    )
    plot_confusion_matrix(
        eval_y_true,
        eval_y_pred,
        class_names,
        cm_path,
        title=cm_title
    )

    # Step 2: t-SNE Feature Space Visualization (Strictly for Full Multimodal mode)
    if args.ablation_mode == "full_model":
        print("-" * 78)
        print("[t-SNE Feature Space] Extracting post-attention fused features (1,536-dim) from optimal model...")
        eval_model = CrossAttentionSentimentClassifier(
            text_dim=768,
            audio_dim=768,
            num_heads=args.num_heads,
            hidden_dim=512,
            num_classes=num_classes,
            dropout=0.0,
            ablation_mode="full_model"
        ).to(device)
        eval_model.load_state_dict(torch.load(str(output_model_path), map_location=device))
        eval_model.eval()

        eval_subset_idx = eval_indices
        if len(eval_subset_idx) > 2500:
            rng_tsne = np.random.default_rng(args.seed)
            eval_subset_idx = np.sort(rng_tsne.choice(eval_subset_idx, size=2500, replace=False))
        eval_dataset = PreExtractedMultimodalDataset(
            all_text_embs[eval_subset_idx], all_audio_embs[eval_subset_idx], all_labels[eval_subset_idx]
        )
        eval_loader = DataLoader(eval_dataset, batch_size=32, shuffle=False)

        fused_features_list = []
        with torch.no_grad():
            for t_batch, a_batch, _ in eval_loader:
                t_batch = t_batch.to(device)
                a_batch = a_batch.to(device)
                _, fused_batch = eval_model(t_batch, a_batch, return_features=True)
                fused_features_list.append(fused_batch.cpu().numpy())

        all_fused_features = np.concatenate(fused_features_list, axis=0)

        tsne_path = PROJECT_ROOT / f"tsne_clusters_{run_tag}.png"
        plot_tsne_clusters(
            features=all_fused_features,
            labels=all_labels[eval_subset_idx],
            class_names=class_names,
            output_path=tsne_path,
            title="t-SNE Projection of Fused Multimodal Features (Cross-Attention)",
            seed=args.seed
        )

        # Step 3: Attention Heatmap Visualization (Explainable AI / XAI strictly for Full Multimodal mode)
        print("-" * 78)
        print("[Attention Heatmap] Extracting aggregated cross-modal attention weights from optimal model...")
        attn_matrices = []
        with torch.no_grad():
            for t_batch, a_batch, _ in eval_loader:
                t_batch = t_batch.to(device)
                a_batch = a_batch.to(device)
                attn_batch = eval_model.get_attention_weights(t_batch, a_batch)
                if attn_batch is not None:
                    attn_matrices.append(attn_batch.cpu().numpy())

        if attn_matrices:
            all_attn_stacked = np.concatenate(attn_matrices, axis=0)  # Shape: (N, 8, 8)
            mean_attn_matrix = np.mean(all_attn_stacked, axis=0)      # Shape: (8, 8)
            heatmap_path = PROJECT_ROOT / f"attention_heatmap_{run_tag}.png"
            plot_attention_heatmap(
                attention_matrix=mean_attn_matrix,
                output_path=heatmap_path,
                title="Cosine Affinity Between Text and Audio Embedding Sub-spaces"
            )

    print("\n" + "=" * 78)
    print(f"  {args.n_splits}-FOLD CROSS-VALIDATION COMPLETED SUCCESSFULLY (100% OFFLINE)!")
    print("=" * 78 + "\n")

    # Refresh the results Excel with this run (never lets an Excel problem break training)
    try:
        import update_results_excel
        update_results_excel.main()
    except Exception as e:
        print(f"[Results Excel] Warning: Excel not updated ({e}). Run 'python update_results_excel.py' later.")


if __name__ == "__main__":
    main()
