"""
Generates every data-driven figure and table of the paper from the real experiment outputs.

Inputs (read-only): ../../Model train/{data/, multimodal_metadata_<mode>.json, multimodal_best_model_<mode>.pth}
                    ../../dataset_audio_metrics.csv
Outputs: ../figures/*.pdf, ../tables/*.tex, paper_numbers.json (every number quoted in the text)

Run from anywhere:  python make_paper_assets.py  [--preview_dir DIR]  (PNG previews for checking)
No training and no feature extraction happens here.
"""
import argparse
import json
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import torch
from scipy.stats import binomtest
from sklearn.manifold import TSNE
from sklearn.metrics import (accuracy_score, auc, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, roc_auc_score, roc_curve, silhouette_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
DATASET = PAPER.parent
MT = DATASET / "Model train"
FIG = PAPER / "figures"
TAB = PAPER / "tables"
sys.path.insert(0, str(MT))
import train as T  # noqa: E402

MODES = ["text_only", "audio_only", "late_fusion", "full_model", "concat_fusion"]
NAME = {"text_only": "Text only", "audio_only": "Audio only", "late_fusion": "Late fusion",
        "full_model": "Cross-attention fusion", "concat_fusion": "Concatenation fusion"}
SHORT = {"text_only": "Text", "audio_only": "Audio", "late_fusion": "Late", "full_model": "X-Attn",
         "concat_fusion": "Concat"}
COL = {"text_only": "#0072B2", "audio_only": "#E69F00", "late_fusion": "#009E73",
       "full_model": "#CC79A7", "concat_fusion": "#D55E00"}
CLASSES = ["Negative", "Neutral", "Positive"]
CCOL = {"Negative": "#C0392B", "Neutral": "#7F8C8D", "Positive": "#1E8449"}
RNG = np.random.default_rng(42)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03, "pdf.fonttype": 42,
})
NUM = {}
PREVIEW = None


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    if PREVIEW:
        fig.savefig(PREVIEW / f"{name}.png", dpi=110)
    plt.close(fig)
    print(f"[fig] {name}")


def tex_write(name, body):
    import re
    body = re.sub(r"(?<=[\s\[])-(\d)", r"$-$\1", body)  # typeset negative numbers with a real minus sign
    (TAB / f"{name}.tex").write_text(body, encoding="utf-8")
    print(f"[tab] {name}")


# ----------------------------------------------------------------------------- data
def load_everything():
    df, text_col, audio_col, label_col = T.discover_and_prepare_dataset(MT / "data")
    labels = LabelEncoder().fit_transform(df[label_col]).astype(np.int64)
    groups = (df[label_col].astype(str) + "_" + df["sentence_id"].astype(str)).values
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    _, test_idx = next(cv.split(np.arange(len(labels)), labels, groups))
    cache = np.load(str(MT / "data" / "multimodal_features_cache.npz"))
    assert np.array_equal(cache["labels"], labels)
    te_t = cache["text_embeddings"][test_idx].astype(np.float32)
    te_a = cache["audio_embeddings"][test_idx].astype(np.float32)
    metas = {m: json.load(open(MT / f"multimodal_metadata_{m}.json", encoding="utf-8")) for m in MODES}
    for m in MODES:
        if metas[m].get("eval_indices"):
            assert np.array_equal(np.array(metas[m]["eval_indices"]), test_idx), m
    return df, labels, groups, test_idx, te_t, te_a, metas


def model_outputs(te_t, te_a):
    probs, feats, models = {}, {}, {}
    for m in MODES:
        net = T.CrossAttentionSentimentClassifier(num_classes=3, dropout=0.0, ablation_mode=m)
        net.load_state_dict(torch.load(str(MT / f"multimodal_best_model_{m}.pth"), map_location="cpu"))
        net.eval()
        P, Fs = [], []
        with torch.no_grad():
            for i in range(0, len(te_t), 512):
                t = torch.tensor(te_t[i:i + 512]); a = torch.tensor(te_a[i:i + 512])
                lo, fe = net(t, a, return_features=True)
                P.append(torch.softmax(lo, 1).numpy()); Fs.append(fe.numpy())
        probs[m], feats[m], models[m] = np.concatenate(P), np.concatenate(Fs), net
    return probs, feats, models


# ----------------------------------------------------------------------------- diagrams
def box(ax, x, y, w, h, text, fc="#FFFFFF", ec="#4D4D4D", lw=1.0, fs=8, bold=False, dashed=False, tc="#111111"):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012", fc=fc, ec=ec, lw=lw,
                       linestyle=(0, (4, 2.5)) if dashed else "-")
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc,
            fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, x0, y0, x1, y1, color="#4D4D4D", lw=1.0, style="-|>", ls="-"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle=style, color=color, lw=lw, linestyle=ls, shrinkA=0, shrinkB=0,
                                mutation_scale=9))


def fig_framework():
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    blue, orange, grey, frozen = "#E8F1FA", "#FDF1DE", "#F2F2F2", "#ECECEC"
    fs = 6.6
    yt, ya, h = 0.66, 0.14, 0.19
    # stage labels
    ax.text(0.15, 0.965, "Stage 1: frozen encoders (run once)", ha="center", fontsize=7.2, color="#333333", fontweight="bold")
    ax.text(0.66, 0.965, "Stage 2: trainable fusion network", ha="center", fontsize=7.2, color="#333333", fontweight="bold")
    ax.plot([0.388, 0.388], [0.04, 0.93], color="#999999", lw=0.8, ls=(0, (3, 3)))
    # inputs
    box(ax, 0.000, yt, 0.115, h, "Bangla sentence\n(transcript)", fc=blue, ec="#0072B2", fs=fs)
    box(ax, 0.000, ya, 0.115, h, "Speech clip\n16 kHz mono\n$\\leq$ 15 s", fc=orange, ec="#E69F00", fs=fs)
    # encoders
    box(ax, 0.135, yt, 0.130, h, "Bangla-BERT\n(frozen)\npooled, 768-d", fc=frozen, dashed=True, fs=fs)
    box(ax, 0.135, ya, 0.130, h, "Wav2Vec2-base\n(frozen)\nmean-pooled, 768-d", fc=frozen, dashed=True, fs=5.8)
    arrow(ax, 0.115, yt + h / 2, 0.135, yt + h / 2); arrow(ax, 0.115, ya + h / 2, 0.135, ya + h / 2)
    # cache
    box(ax, 0.285, 0.40, 0.088, 0.20, "Feature\ncache\n(.npz)", fc=grey, fs=fs)
    arrow(ax, 0.265, yt + h / 2, 0.30, 0.60); arrow(ax, 0.265, ya + h / 2, 0.30, 0.40)
    # projections
    box(ax, 0.405, yt, 0.130, h, "Text projection\nLN, Linear, GELU\n$\\tilde{\\mathbf{t}}\\in\\mathbb{R}^{768}$", fc=blue, ec="#0072B2", fs=5.9)
    box(ax, 0.405, ya, 0.130, h, "Audio projection\nLN, Linear, GELU\n$\\tilde{\\mathbf{a}}\\in\\mathbb{R}^{768}$", fc=orange, ec="#E69F00", fs=5.9)
    arrow(ax, 0.373, 0.55, 0.405, yt + 0.05); arrow(ax, 0.373, 0.45, 0.405, ya + h - 0.05)
    ax.text(0.470, 0.50, "training only:\nnoise $\\sigma$=0.05\ninput dropout 0.25\nmodality dropout\n15% + 15%",
            ha="center", va="center", fontsize=5.9, color="#555555", style="italic", linespacing=1.2)
    # fusion operator
    box(ax, 0.560, 0.08, 0.215, 0.82, "", fc="#FFF7F2", ec="#D55E00", lw=1.2)
    ax.text(0.6675, 0.855, "Fusion operator $\\Phi$", ha="center", fontsize=7, fontweight="bold", color="#A04000")
    items = [("Concatenation $[\\tilde{\\mathbf{t}};\\tilde{\\mathbf{a}}]$", True),
             ("Late fusion $(\\mathbf{z}_t+\\mathbf{z}_a)/2$", False),
             ("Bi-directional cross-attention", False),
             ("Unimodal: $\\tilde{\\mathbf{t}}$ or $\\tilde{\\mathbf{a}}$", False)]
    for k, (lab, best) in enumerate(items):
        y0 = 0.68 - k * 0.17
        box(ax, 0.570, y0, 0.195, 0.12, lab, fc="#FFFFFF", ec="#D55E00" if best else "#BBBBBB",
            lw=1.2 if best else 0.7, fs=6.0, bold=best)
    arrow(ax, 0.535, yt + h / 2, 0.560, 0.70); arrow(ax, 0.535, ya + h / 2, 0.560, 0.30)
    # classifier + output
    box(ax, 0.795, 0.38, 0.100, 0.24, "MLP head\n$d\\to512$\n$\\to128\\to3$", fc=grey, fs=fs)
    arrow(ax, 0.775, 0.50, 0.795, 0.50)
    box(ax, 0.915, 0.33, 0.083, 0.34, "Softmax\n\nNegative\nNeutral\nPositive", fc="#FDEDEC", ec="#C0392B", lw=1.2, fs=6.4)
    arrow(ax, 0.895, 0.50, 0.915, 0.50)
    save(fig, "fig_framework")


def fig_fusion_operators():
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1, 1, 1.6]})
    for ax in axes:
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    blue, orange = "#E8F1FA", "#FDF1DE"
    fs = 6.8
    ax = axes[0]
    box(ax, 0.04, 0.05, 0.42, 0.14, "$\\tilde{\\mathbf{t}}\\in\\mathbb{R}^{768}$", fc=blue, ec="#0072B2", fs=fs)
    box(ax, 0.54, 0.05, 0.42, 0.14, "$\\tilde{\\mathbf{a}}\\in\\mathbb{R}^{768}$", fc=orange, ec="#E69F00", fs=fs)
    box(ax, 0.08, 0.38, 0.84, 0.17, "$[\\tilde{\\mathbf{t}};\\tilde{\\mathbf{a}}]\\in\\mathbb{R}^{1536}$", fc="#FFFFFF", fs=fs)
    box(ax, 0.22, 0.72, 0.56, 0.15, "MLP $\\to\\mathbf{z}$", fc="#F2F2F2", fs=fs)
    arrow(ax, 0.25, 0.19, 0.38, 0.38); arrow(ax, 0.75, 0.19, 0.62, 0.38); arrow(ax, 0.5, 0.55, 0.5, 0.72)
    ax.text(0.5, 0.96, "(a) Concatenation", ha="center", fontsize=8)
    ax = axes[1]
    box(ax, 0.04, 0.05, 0.42, 0.14, "$\\tilde{\\mathbf{t}}$", fc=blue, ec="#0072B2", fs=fs)
    box(ax, 0.54, 0.05, 0.42, 0.14, "$\\tilde{\\mathbf{a}}$", fc=orange, ec="#E69F00", fs=fs)
    box(ax, 0.04, 0.37, 0.42, 0.16, "MLP$_t\\to\\mathbf{z}_t$", fc="#F2F2F2", fs=fs)
    box(ax, 0.54, 0.37, 0.42, 0.16, "MLP$_a\\to\\mathbf{z}_a$", fc="#F2F2F2", fs=fs)
    box(ax, 0.12, 0.72, 0.76, 0.15, "$\\mathbf{z}=(\\mathbf{z}_t+\\mathbf{z}_a)/2$", fc="#FFFFFF", fs=fs)
    arrow(ax, 0.25, 0.19, 0.25, 0.37); arrow(ax, 0.75, 0.19, 0.75, 0.37)
    arrow(ax, 0.25, 0.53, 0.40, 0.72); arrow(ax, 0.75, 0.53, 0.60, 0.72)
    ax.text(0.5, 0.96, "(b) Late fusion", ha="center", fontsize=8)
    ax = axes[2]
    box(ax, 0.06, 0.03, 0.30, 0.12, "$\\tilde{\\mathbf{t}}$", fc=blue, ec="#0072B2", fs=fs)
    box(ax, 0.64, 0.03, 0.30, 0.12, "$\\tilde{\\mathbf{a}}$", fc=orange, ec="#E69F00", fs=fs)
    box(ax, 0.02, 0.28, 0.44, 0.27, "MHA($Q$=$\\tilde{\\mathbf{t}}$, $K$=$V$=$\\tilde{\\mathbf{a}}$)\n+ residual, LN\n+ FFN, residual, LN", fc="#FFFFFF", fs=6.3)
    box(ax, 0.54, 0.28, 0.44, 0.27, "MHA($Q$=$\\tilde{\\mathbf{a}}$, $K$=$V$=$\\tilde{\\mathbf{t}}$)\n+ residual, LN\n+ FFN, residual, LN", fc="#FFFFFF", fs=6.3)
    arrow(ax, 0.16, 0.15, 0.16, 0.28); arrow(ax, 0.84, 0.15, 0.84, 0.28)
    arrow(ax, 0.70, 0.15, 0.40, 0.28, color="#E69F00"); arrow(ax, 0.30, 0.15, 0.60, 0.28, color="#0072B2")
    box(ax, 0.20, 0.66, 0.60, 0.12, "$[\\mathbf{h}_t;\\mathbf{h}_a]\\in\\mathbb{R}^{1536}$", fc="#FFFFFF", fs=fs)
    box(ax, 0.32, 0.84, 0.36, 0.10, "MLP $\\to\\mathbf{z}$", fc="#F2F2F2", fs=fs)
    arrow(ax, 0.24, 0.55, 0.40, 0.66); arrow(ax, 0.76, 0.55, 0.60, 0.66); arrow(ax, 0.5, 0.78, 0.5, 0.84)
    ax.text(0.5, 0.985, "(c) Bi-directional cross-attention (8 heads)", ha="center", fontsize=8)
    save(fig, "fig_fusion_operators")


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(7.2, 1.75))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    steps = [("1. Corpus", "2,100 scripted\nsentences\n700 per class"),
             ("2. Recording", "12 speakers\n25,199 clips\n32.4 h"),
             ("3. Curation", "serial-ID\nlinking, audio\naudit, metrics"),
             ("4. Features", "frozen BERT\n+ Wav2Vec2\ncached once"),
             ("5. Split", "sentence-\ngrouped 80/20\n+ 5-fold CV"),
             ("6. Training", "5 models\nsame folds\nearly stopping"),
             ("7. Evaluation", "held-out test\nMcNemar, CIs\nanalyses")]
    w, gap = 0.128, 0.0145
    for i, (hd, s) in enumerate(steps):
        x = 0.003 + i * (w + gap)
        key = i in (4, 6)
        box(ax, x, 0.08, w, 0.84, "", fc="#FFF7F2" if key else "#F4F7FB", ec="#D55E00" if key else "#5B7DB1", lw=1.0)
        ax.text(x + w / 2, 0.77, hd, ha="center", va="center", fontsize=6.6, fontweight="bold")
        ax.text(x + w / 2, 0.40, s, ha="center", va="center", fontsize=5.8, color="#333333", linespacing=1.35)
        if i < len(steps) - 1:
            arrow(ax, x + w, 0.5, x + w + gap, 0.5)
    save(fig, "fig_pipeline")


# ----------------------------------------------------------------------------- dataset
def dataset_assets(df):
    met = pd.read_csv(DATASET / "dataset_audio_metrics.csv")
    spk = sorted(met.speaker.unique())
    sid = {s: f"S{i + 1:02d}" for i, s in enumerate(spk)}
    used = set(df["speaker"].unique())
    rows = []
    for s in spk:
        d = met[met.speaker == s]
        rows.append({"id": sid[s], "gender": d.gender.iloc[0], "clips": len(d), "hours": d.duration.sum() / 3600,
                     "mean": d.duration.mean(), "std": d.duration.std(), "used": s in used})
    st = pd.DataFrame(rows)
    NUM["dataset"] = {"speakers": len(spk), "male": int((st.gender == "Male").sum()),
                      "female": int((st.gender == "Female").sum()), "clips": int(len(met)),
                      "hours": round(met.duration.sum() / 3600, 2), "mean_dur": round(met.duration.mean(), 2),
                      "std_dur": round(met.duration.std(), 2), "min_dur": round(met.duration.min(), 2),
                      "max_dur": round(met.duration.max(), 2), "bench_clips": int(len(df)),
                      "bench_speakers": len(used),
                      "bench_male": int(st[st.used & (st.gender == "Male")].shape[0]),
                      "bench_female": int(st[st.used & (st.gender == "Female")].shape[0]),
                      "withheld": [r.id for r in st.itertuples() if not r.used],
                      "sr_counts": {str(k): int(v) for k, v in met.sample_rate.value_counts().items()},
                      "stereo": int((met.channels == 2).sum()), "mono": int((met.channels == 1).sum()),
                      "per_class_dur": {c: [round(met[met.category == c].duration.mean(), 2),
                                            round(met[met.category == c].duration.std(), 2)] for c in CLASSES}}
    words = df["text"].astype(str).str.split().str.len()
    uniq = df.drop_duplicates("sentence_id")
    uw = uniq["text"].astype(str).str.split().str.len()
    NUM["dataset"]["words_mean"] = round(float(uw.mean()), 2)
    NUM["dataset"]["words_min"] = int(uw.min()); NUM["dataset"]["words_max"] = int(uw.max())
    NUM["dataset"]["unique_texts"] = int(df["text"].nunique())
    vocab = set(w for t in uniq["text"].astype(str) for w in t.split())
    NUM["dataset"]["vocab"] = len(vocab)
    # table
    body = ["\\begin{tabular}{llrrc}", "\\toprule",
            "Speaker & Gender & Clips & Hours & Duration (s), mean $\\pm$ sd \\\\", "\\midrule"]
    for r in st.itertuples():
        mark = "" if r.used else "$^{\\dagger}$"
        body.append(f"{r.id}{mark} & {r.gender} & {r.clips:,} & {r.hours:.2f} & {r.mean:.2f} $\\pm$ {r.std:.2f} \\\\")
    body += ["\\midrule",
             f"Total & 7 M / 5 F & {len(met):,} & {met.duration.sum() / 3600:.2f} & {met.duration.mean():.2f} $\\pm$ {met.duration.std():.2f} \\\\",
             "\\bottomrule", "\\end{tabular}"]
    tex_write("tab_speakers", "\n".join(body).replace(",", "{,}"))
    # figure
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.25), gridspec_kw={"width_ratios": [1.35, 1, 1]})
    ax = axes[0]
    c = ["#2E86C1" if g == "Male" else "#C2185B" for g in st.gender]
    bars = ax.bar(st.id, st.hours, color=c, alpha=[1 if u else 0.35 for u in st.used] if False else 1)
    for b, u in zip(bars, st.used):
        if not u:
            b.set_hatch("///"); b.set_alpha(0.45)
    ax.set_ylabel("Recorded hours"); ax.set_title("(a) Hours per speaker")
    ax.tick_params(axis="x", rotation=90)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#2E86C1"), plt.Rectangle((0, 0), 1, 1, color="#C2185B"),
                       plt.Rectangle((0, 0), 1, 1, fc="white", ec="grey", hatch="///")],
              labels=["Male", "Female", "withheld"], loc="upper left", ncol=3, frameon=False, fontsize=6.8)
    ax.set_ylim(0, 4.6)
    ax = axes[1]
    data = [met[met.category == k].duration.clip(upper=12).values for k in CLASSES]
    vp = ax.violinplot(data, showmedians=True, widths=0.8)
    for pc, k in zip(vp["bodies"], CLASSES):
        pc.set_facecolor(CCOL[k]); pc.set_alpha(0.55)
    for part in ("cmedians", "cmins", "cmaxes", "cbars"):
        vp[part].set_color("#333333"); vp[part].set_linewidth(0.8)
    ax.set_xticks([1, 2, 3], CLASSES, fontsize=7); ax.set_ylabel("Clip duration (s)"); ax.set_title("(b) Duration by class (clipped at 12 s)")
    ax = axes[2]
    uniq2 = uniq.assign(w=uw.values)
    bins = np.arange(1.5, 21.5, 1)
    for k in CLASSES:
        ax.hist(uniq2[uniq2.sentiment == k].w, bins=bins, histtype="step", lw=1.3, color=CCOL[k], label=k)
    ax.set_xlabel("Words per sentence"); ax.set_ylabel("Sentences"); ax.set_title("(c) Sentence length")
    ax.legend(frameon=False)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_dataset")
    return sid


# ----------------------------------------------------------------------------- results
def cluster_bootstrap(y, preds, grp, B=1000):
    """Sentence-clustered bootstrap: resample sentence groups (all their speakers) with replacement."""
    ug, inv = np.unique(grp, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(ug))]
    out = {m: {"acc": [], "f1": []} for m in preds}
    diffs = {m: [] for m in preds}
    for _ in range(B):
        pick = RNG.integers(0, len(ug), len(ug))
        idx = np.concatenate([members[g] for g in pick])
        yb = y[idx]
        accs = {}
        for m, p in preds.items():
            a = accuracy_score(yb, p[idx]); out[m]["acc"].append(a); accs[m] = a
            out[m]["f1"].append(f1_score(yb, p[idx], average="macro"))
        for m in preds:
            diffs[m].append(accs["concat_fusion"] - accs[m])
    ci = {m: {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in d.items()} for m, d in out.items()}
    dci = {m: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for m, v in diffs.items()}
    return ci, dci


def holm(pvals):
    order = np.argsort(pvals); k = len(pvals); adj = np.empty(k); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (k - r) * pvals[i])); adj[i] = run
    return adj


def results_assets(y, probs, metas, grp):
    preds = {m: probs[m].argmax(1) for m in MODES}
    for m in MODES:
        if metas[m].get("eval_y_pred"):
            assert np.array_equal(np.array(metas[m]["eval_y_pred"]), preds[m]), m
        assert abs(accuracy_score(y, preds[m]) - metas[m]["test_metrics"]["accuracy"]) < 1e-9, m
    ci, dci = cluster_bootstrap(y, preds, grp)
    R = {}
    for m in MODES:
        mt, tm = metas[m]["metrics"], metas[m]["test_metrics"]
        Y1 = np.eye(3)[y]
        R[m] = {"cv_acc": mt["accuracy"] * 100, "cv_acc_sd": mt["std_accuracy"] * 100,
                "cv_f1": mt["macro_f1"] * 100, "cv_f1_sd": mt["std_macro_f1"] * 100,
                "te_acc": tm["accuracy"] * 100, "te_f1": tm["macro_f1"] * 100,
                "te_p": tm["macro_precision"] * 100, "te_r": tm["macro_recall"] * 100,
                "acc_ci": [v * 100 for v in ci[m]["acc"]], "f1_ci": [v * 100 for v in ci[m]["f1"]],
                "diff_ci": [v * 100 for v in dci[m]],
                "auc": float(roc_auc_score(Y1, probs[m], average="macro", multi_class="ovr")) * 100,
                "ap": float(average_precision_score(Y1, probs[m], average="macro")) * 100,
                "per_class_f1": [float(v) * 100 for v in f1_score(y, preds[m], average=None)],
                "per_class_p": [float(v) * 100 for v in
                                np.diag(confusion_matrix(y, preds[m])) / confusion_matrix(y, preds[m]).sum(0)],
                "per_class_r": [float(v) * 100 for v in
                                np.diag(confusion_matrix(y, preds[m])) / confusion_matrix(y, preds[m]).sum(1)],
                "folds": [f["accuracy"] * 100 for f in metas[m]["fold_metrics"]],
                "fold_f1": [f["macro_f1"] * 100 for f in metas[m]["fold_metrics"]],
                "best_epochs": [f["best_epoch"] for f in metas[m]["fold_metrics"]],
                "stopped": [f["stopped_epoch"] for f in metas[m]["fold_metrics"]]}
    NUM["results"] = R
    # pairwise McNemar (all pairs, Holm over 10 tests)
    pairs, pv, bc = [], [], []
    ok = {m: preds[m] == y for m in MODES}
    for i, a in enumerate(MODES):
        for b in MODES[i + 1:]:
            n01 = int(np.sum(ok[a] & ~ok[b])); n10 = int(np.sum(~ok[a] & ok[b]))
            pairs.append((a, b)); bc.append((n01, n10)); pv.append(binomtest(n01, n01 + n10, 0.5).pvalue)
    adj = holm(np.array(pv))
    NUM["mcnemar_pairs"] = [{"a": a, "b": b, "a_only": n01, "b_only": n10, "p": float(p), "p_holm": float(h)}
                            for (a, b), (n01, n10), p, h in zip(pairs, bc, pv, adj)]
    # ---- main table
    best_te = max(MODES, key=lambda m: R[m]["te_f1"])
    def bf(m, s):
        return f"\\textbf{{{s}}}" if m == best_te else s
    nparam = {m: sum(p.numel() for p in T.CrossAttentionSentimentClassifier(num_classes=3, ablation_mode=m).parameters()) / 1e6
              for m in MODES}
    NUM["params_M"] = nparam
    lines = ["\\begin{tabular}{lccccccc}", "\\toprule",
             "& & \\multicolumn{2}{c}{5-fold CV (mean $\\pm$ sd)} & \\multicolumn{4}{c}{Held-out test ($n=4{,}620$)} \\\\",
             "\\cmidrule(lr){3-4}\\cmidrule(lr){5-8}",
             "Model & Params (M) & Acc. (\\%) & Macro-F1 (\\%) & Acc. (\\%) & 95\\% CI & Macro-F1 (\\%) & 95\\% CI \\\\",
             "\\midrule"]
    groups_ = [("Unimodal", ["text_only", "audio_only"]), ("Multimodal", ["late_fusion", "full_model", "concat_fusion"])]
    for gname, ms in groups_:
        lines.append(f"\\multicolumn{{8}}{{l}}{{\\textit{{{gname}}}}} \\\\")
        for m in ms:
            r = R[m]
            lines.append(" & ".join([
                bf(m, NAME[m]), f"{nparam[m]:.2f}", bf(m, f"{r['cv_acc']:.2f} $\\pm$ {r['cv_acc_sd']:.2f}"),
                bf(m, f"{r['cv_f1']:.2f} $\\pm$ {r['cv_f1_sd']:.2f}"), bf(m, f"{r['te_acc']:.2f}"),
                f"[{r['acc_ci'][0]:.1f}, {r['acc_ci'][1]:.1f}]", bf(m, f"{r['te_f1']:.2f}"),
                f"[{r['f1_ci'][0]:.1f}, {r['f1_ci'][1]:.1f}]"]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    tex_write("tab_main_results", "\n".join(lines))
    # ---- per-class table
    lines = ["\\begin{tabular}{l" + "ccc" * 3 + "}", "\\toprule",
             "& \\multicolumn{3}{c}{Negative} & \\multicolumn{3}{c}{Neutral} & \\multicolumn{3}{c}{Positive} \\\\",
             "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}",
             "Model & P & R & F1 & P & R & F1 & P & R & F1 \\\\", "\\midrule"]
    for m in MODES:
        r = R[m]; cells = []
        for k in range(3):
            cells += [f"{r['per_class_p'][k]:.1f}", f"{r['per_class_r'][k]:.1f}", f"{r['per_class_f1'][k]:.1f}"]
        lines.append(NAME[m] + " & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    tex_write("tab_per_class", "\n".join(lines))
    # ---- significance table (concat vs others and cross-attention vs others)
    def row(a, b):
        for d in NUM["mcnemar_pairs"]:
            if d["a"] == a and d["b"] == b:
                return d["a_only"], d["b_only"], d["p"], d["p_holm"]
            if d["a"] == b and d["b"] == a:
                return d["b_only"], d["a_only"], d["p"], d["p_holm"]
    def fp(p):
        if p < 1e-4:
            m_, e_ = f"{p:.1e}".split("e")
            return f"${m_}\\times10^{{{int(e_)}}}$"
        return f"{p:.3f}"
    lines = ["\\begin{tabular}{llrrccc}", "\\toprule",
             "Reference & Compared with & $n_{10}$ & $n_{01}$ & $p$ & $p_{\\mathrm{Holm}}$ & $\\Delta$Acc (\\%) [95\\% CI] \\\\",
             "\\midrule"]
    for ref in ["concat_fusion", "full_model"]:
        first = True
        for m in MODES:
            if m == ref:
                continue
            n10, n01, p, ph = row(ref, m)
            delta = R[ref]["te_acc"] - R[m]["te_acc"]
            dci_txt = ""
            if ref == "concat_fusion":
                dci_txt = f" [{R[m]['diff_ci'][0]:.1f}, {R[m]['diff_ci'][1]:.1f}]"
            lines.append(f"{NAME[ref] if first else ''} & {NAME[m]} & {n10} & {n01} & {fp(p)} & {fp(ph)} & "
                         f"{delta:+.2f}{dci_txt} \\\\")
            first = False
        if ref == "concat_fusion":
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    tex_write("tab_significance", "\n".join(lines))
    # ---- AUC table
    lines = ["\\begin{tabular}{lcc}", "\\toprule", "Model & Macro AUC-ROC (\\%) & Macro AP (\\%) \\\\", "\\midrule"]
    for m in MODES:
        lines.append(f"{NAME[m]} & {R[m]['auc']:.2f} & {R[m]['ap']:.2f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    tex_write("tab_auc", "\n".join(lines))

    # ---- figure: main bars
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4))
    x = np.arange(len(MODES))
    ax = axes[0]
    ax.bar(x, [R[m]["cv_acc"] for m in MODES], yerr=[R[m]["cv_acc_sd"] for m in MODES], color=[COL[m] for m in MODES],
           capsize=3, error_kw=dict(lw=0.8), width=0.65)
    for i, m in enumerate(MODES):
        ax.text(i, R[m]["cv_acc"] + R[m]["cv_acc_sd"] + 0.4, f"{R[m]['cv_acc']:.1f}", ha="center", fontsize=7)
    ax.set_xticks(x, [SHORT[m] for m in MODES]); ax.set_ylim(65, 85); ax.set_ylabel("Accuracy (%)")
    ax.set_title("(a) 5-fold CV accuracy (mean $\\pm$ sd)")
    ax = axes[1]
    v = [R[m]["te_f1"] for m in MODES]
    lo = [R[m]["te_f1"] - R[m]["f1_ci"][0] for m in MODES]; hi = [R[m]["f1_ci"][1] - R[m]["te_f1"] for m in MODES]
    ax.bar(x, v, yerr=[lo, hi], color=[COL[m] for m in MODES], capsize=3, error_kw=dict(lw=0.8), width=0.65)
    for i, m in enumerate(MODES):
        ax.text(i, R[m]["f1_ci"][1] + 0.4, f"{v[i]:.1f}", ha="center", fontsize=7)
    ax.set_xticks(x, [SHORT[m] for m in MODES]); ax.set_ylim(65, 85); ax.set_ylabel("Macro-F1 (%)")
    ax.set_title("(b) Held-out test macro-F1 (95% cluster-bootstrap CI)")
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig_main_results")

    # ---- figure: per-class F1
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    w = 0.16
    for i, m in enumerate(MODES):
        ax.bar(np.arange(3) + (i - 2) * w, R[m]["per_class_f1"], w, color=COL[m], label=SHORT[m])
    ax.set_xticks(range(3), CLASSES); ax.set_ylim(60, 86); ax.set_ylabel("Test F1 (%)")
    ax.legend(ncol=3, frameon=False, fontsize=6.8, loc="upper left")
    save(fig, "fig_per_class_f1")

    # ---- figure: confusion matrices
    show = ["text_only", "audio_only", "full_model", "concat_fusion"]
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.05))
    for ax, m in zip(axes, show):
        cm = confusion_matrix(y, preds[m]); cmn = cm / cm.sum(1, keepdims=True)
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cm[i, j]}\n{cmn[i, j] * 100:.1f}%", ha="center", va="center", fontsize=6.3,
                        color="white" if cmn[i, j] > 0.55 else "#222222")
        ax.set_xticks(range(3), ["Neg", "Neu", "Pos"]); ax.set_yticks(range(3), ["Neg", "Neu", "Pos"])
        ax.set_title(NAME[m], fontsize=8); ax.grid(False)
        ax.set_xlabel("Predicted")
        if m == show[0]:
            ax.set_ylabel("True")
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig_confusion")

    # ---- figure: ROC / PR for best model + macro AUC of all
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    m = "concat_fusion"; Y1 = np.eye(3)[y]
    for k, cname in enumerate(CLASSES):
        fpr, tpr, _ = roc_curve(Y1[:, k], probs[m][:, k])
        axes[0].plot(fpr, tpr, color=CCOL[cname], lw=1.3, label=f"{cname} (AUC {auc(fpr, tpr) * 100:.1f})")
        pr, rc, _ = precision_recall_curve(Y1[:, k], probs[m][:, k])
        axes[1].plot(rc, pr, color=CCOL[cname], lw=1.3,
                     label=f"{cname} (AP {average_precision_score(Y1[:, k], probs[m][:, k]) * 100:.1f})")
    axes[0].plot([0, 1], [0, 1], color="#999999", lw=0.8, ls="--")
    axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("True positive rate")
    axes[0].set_title("(a) One-vs-rest ROC, concatenation fusion")
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
    axes[1].set_title("(b) One-vs-rest precision-recall")
    for a in axes:
        a.legend(frameon=False, loc="lower right" if a is axes[0] else "lower left")
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig_roc_pr")

    # ---- figure: pairwise McNemar matrix
    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    n = len(MODES); M_ = np.full((n, n), np.nan); txt = [["" for _ in range(n)] for _ in range(n)]
    for d in NUM["mcnemar_pairs"]:
        i, j = MODES.index(d["a"]), MODES.index(d["b"])
        val = -np.log10(max(d["p_holm"], 1e-30))
        M_[i, j] = M_[j, i] = val
        sign_ij = "+" if d["a_only"] > d["b_only"] else "−"
        txt[i][j] = f"{sign_ij}\n{d['p_holm']:.0e}" if d["p_holm"] < 0.001 else f"{sign_ij}\n{d['p_holm']:.3f}"
        txt[j][i] = ("−" if sign_ij == "+" else "+") + txt[i][j][1:]
    im = ax.imshow(M_, cmap="OrRd", vmin=0, vmax=8)
    for i in range(n):
        for j in range(n):
            if i != j:
                ax.text(j, i, txt[i][j], ha="center", va="center", fontsize=5.8,
                        color="white" if M_[i, j] > 5 else "#222222")
    ax.set_xticks(range(n), [SHORT[m] for m in MODES]); ax.set_yticks(range(n), [SHORT[m] for m in MODES])
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.set_label("$-\\log_{10} p_{\\mathrm{Holm}}$ (capped at 8)", fontsize=7)
    ax.set_title("Pairwise McNemar tests (row vs column)", fontsize=8.5)
    save(fig, "fig_mcnemar_matrix")

    # ---- figure: fold-wise accuracy
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    for m in MODES:
        ax.plot(range(1, 6), R[m]["folds"], marker="o", ms=3.5, lw=1.2, color=COL[m], label=SHORT[m])
    ax.set_xticks(range(1, 6)); ax.set_xlabel("Cross-validation fold"); ax.set_ylabel("Validation accuracy (%)")
    ax.legend(ncol=3, frameon=False, fontsize=6.8, loc="lower left"); ax.set_ylim(66, 86)
    save(fig, "fig_folds")
    return preds


def complementarity_and_fairness(y, preds, df, test_idx, sid, grp):
    ok = {m: preds[m] == y for m in MODES}
    t, a, c = ok["text_only"], ok["audio_only"], ok["concat_fusion"]
    cats = {"both right": t & a, "text only right": t & ~a, "audio only right": ~t & a, "both wrong": ~t & ~a}
    comp = {k: {"share": float(v.mean() * 100), "concat_acc": float(c[v].mean() * 100),
                "xattn_acc": float(ok["full_model"][v].mean() * 100)} for k, v in cats.items()}
    NUM["complementarity"] = comp
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    keys = list(cats)
    xs = np.arange(len(keys))
    ax.bar(xs - 0.2, [comp[k]["share"] for k in keys], 0.4, color="#9E9E9E", label="Share of test clips")
    ax.bar(xs + 0.2, [comp[k]["concat_acc"] for k in keys], 0.4, color=COL["concat_fusion"], label="Concat accuracy")
    for i, k in enumerate(keys):
        ax.text(i - 0.2, comp[k]["share"] + 1.5, f"{comp[k]['share']:.1f}", ha="center", fontsize=6.5)
        ax.text(i + 0.2, comp[k]["concat_acc"] + 1.5, f"{comp[k]['concat_acc']:.1f}", ha="center", fontsize=6.5)
    ax.set_xticks(xs, ["both\nright", "text\nonly right", "audio\nonly right", "both\nwrong"])
    ax.set_ylabel("%"); ax.set_ylim(0, 112); ax.legend(frameon=False, fontsize=6.8, loc="upper center", ncol=2)
    save(fig, "fig_complementarity")

    # per speaker / gender
    spk = df["speaker"].values[test_idx]
    met = pd.read_csv(DATASET / "dataset_audio_metrics.csv")
    gmap = met.drop_duplicates("speaker").set_index("speaker").gender.to_dict()
    gen = np.array([gmap[s] for s in spk])
    per = []
    for s in sorted(set(spk)):
        mk = spk == s
        per.append({"id": sid[s], "gender": gmap[s], "n": int(mk.sum()),
                    **{m: float(accuracy_score(y[mk], preds[m][mk]) * 100) for m in MODES}})
    per = pd.DataFrame(per)
    NUM["per_speaker"] = per.to_dict(orient="records")
    gtab = {}
    for g in ["Male", "Female"]:
        mk = gen == g
        gtab[g] = {"n": int(mk.sum()), "speakers": int(per[per.gender == g].shape[0]),
                   **{m: {"acc": float(accuracy_score(y[mk], preds[m][mk]) * 100),
                          "f1": float(f1_score(y[mk], preds[m][mk], average="macro") * 100)} for m in MODES}}
    NUM["gender"] = gtab
    lines = ["\\begin{tabular}{lcccccc}", "\\toprule",
             "& \\multicolumn{2}{c}{Male ($" + f"{gtab['Male']['speakers']}" + "$ spk., $n=" + f"{gtab['Male']['n']:,}".replace(",", "{,}") + "$)} & "
             "\\multicolumn{2}{c}{Female ($" + f"{gtab['Female']['speakers']}" + "$ spk., $n=" + f"{gtab['Female']['n']:,}".replace(",", "{,}") + "$)} & \\\\",
             "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
             "Model & Acc. & Macro-F1 & Acc. & Macro-F1 & $|\\Delta$Acc$|$ \\\\", "\\midrule"]
    for m in MODES:
        a1, f1_, a2, f2 = gtab["Male"][m]["acc"], gtab["Male"][m]["f1"], gtab["Female"][m]["acc"], gtab["Female"][m]["f1"]
        lines.append(f"{NAME[m]} & {a1:.2f} & {f1_:.2f} & {a2:.2f} & {f2:.2f} & {abs(a1 - a2):.2f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    tex_write("tab_gender", "\n".join(lines))
    fig, ax = plt.subplots(figsize=(7.2, 2.2))
    per = per.sort_values("concat_fusion")
    xs = np.arange(len(per))
    for m, off in [("text_only", -0.24), ("audio_only", -0.08), ("full_model", 0.08), ("concat_fusion", 0.24)]:
        ax.vlines(xs + off, 50, per[m], color=COL[m], lw=1.0, alpha=0.7)
        ax.scatter(xs + off, per[m], color=COL[m], s=14, zorder=3, label=SHORT[m])
    ax.set_xticks(xs, [f"{r.id}\n({r.gender[0]})" for r in per.itertuples()])
    ax.set_ylim(50, 100); ax.set_ylabel("Test accuracy (%)")
    ax.axhline(NUM["results"]["concat_fusion"]["te_acc"], color=COL["concat_fusion"], lw=0.8, ls="--")
    ax.legend(ncol=4, frameon=False, loc="upper left", fontsize=6.8)
    save(fig, "fig_speakers")


def error_analysis(y, preds, df, test_idx):
    met = pd.read_csv(DATASET / "dataset_audio_metrics.csv")
    met["key"] = met.filepath.str.replace("\\", "/", regex=False)
    dkey = df["audio_path"].str.replace("../", "", regex=False).values[test_idx]
    dur = met.set_index("key").duration.reindex(dkey).values
    words = df["text"].astype(str).str.split().str.len().values[test_idx]
    NUM["test_duration_missing"] = int(np.isnan(dur).sum())
    db = pd.qcut(dur, 4, labels=["Q1 (short)", "Q2", "Q3", "Q4 (long)"])
    wb = pd.cut(words, [0, 6, 8, 10, 30], labels=["$\\leq$6", "7–8", "9–10", "$\\geq$11"])
    res = {"duration": {}, "words": {}}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.2))
    for ax, (key, b) in zip(axes, [("duration", db), ("words", wb)]):
        cats = list(b.categories)
        for m in ["text_only", "audio_only", "concat_fusion"]:
            accs = [accuracy_score(y[b == c], preds[m][b == c]) * 100 for c in cats]
            res[key][m] = accs
            ax.plot(range(len(cats)), accs, marker="o", ms=3.5, lw=1.2, color=COL[m], label=SHORT[m])
        res[key]["n"] = [int((b == c).sum()) for c in cats]
        ax.set_xticks(range(len(cats)), cats); ax.set_ylabel("Test accuracy (%)"); ax.set_ylim(60, 88)
    q = np.nanquantile(dur, [0.25, 0.5, 0.75])
    res["duration_q"] = [float(v) for v in q]
    axes[0].set_xlabel("Clip duration quartile"); axes[0].set_title("(a) Accuracy vs. clip duration")
    axes[1].set_xlabel("Words per sentence"); axes[1].set_title("(b) Accuracy vs. sentence length")
    axes[0].legend(frameon=False, ncol=3, fontsize=6.8, loc="lower center")
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig_error_bins")
    NUM["error_bins"] = res


def representation_assets(y, feats, te_t, te_a, models):
    sub = np.sort(np.random.default_rng(7).choice(len(y), size=1500, replace=False))
    spaces = {"Text embedding $\\mathbf{t}$": te_t[sub], "Audio embedding $\\mathbf{a}$": te_a[sub],
              "Cross-attention fused": feats["full_model"][sub], "Concatenation fused": feats["concat_fusion"][sub]}
    sil = {}
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.05))
    for ax, (name, X) in zip(axes, spaces.items()):
        Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
        s = float(silhouette_score(Xn, y[sub], metric="cosine"))
        sil[name] = s
        Z = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto", random_state=42).fit_transform(Xn)
        for k, cname in enumerate(CLASSES):
            mk = y[sub] == k
            ax.scatter(Z[mk, 0], Z[mk, 1], s=1.6, alpha=0.6, color=CCOL[cname], label=cname, rasterized=True)
        ax.set_title(f"{name}\nsilhouette = {s:.3f}", fontsize=7.4); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, markerscale=5, frameon=False, fontsize=7, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(w_pad=0.4)
    save(fig, "fig_tsne")
    NUM["silhouette"] = {k.split(" $")[0] if "$" in k else k: v for k, v in sil.items()}
    # Proposition check: single-token MHA == W_o W_v a + b exactly
    net = models["full_model"]
    with torch.no_grad():
        t = net.text_proj(torch.tensor(te_t[:512])).unsqueeze(1)
        a = net.audio_proj(torch.tensor(te_a[:512])).unsqueeze(1)
        mha = net.cross_attention.text_to_audio_attn
        out, w = mha(t, a, a, need_weights=True)
        d = mha.embed_dim
        Wv, bv = mha.in_proj_weight[2 * d:], mha.in_proj_bias[2 * d:]
        direct = mha.out_proj(a @ Wv.T + bv)
        perm_q = mha(t[torch.randperm(len(t))], a, a)[0]
    NUM["proposition_check"] = {"max_abs_diff_direct": float((out - direct).abs().max()),
                                "attn_weight_min": float(w.min()), "attn_weight_max": float(w.max()),
                                "max_abs_diff_shuffled_query": float((out - perm_q).abs().max())}


def complexity_assets():
    rows = {}
    for m in MODES:
        net = T.CrossAttentionSentimentClassifier(num_classes=3, dropout=0.0, ablation_mode=m).eval()
        t1, a1 = torch.randn(1, 768), torch.randn(1, 768)
        tb, ab = torch.randn(256, 768), torch.randn(256, 768)
        with torch.no_grad():
            for _ in range(20):
                net(t1, a1)
            s = time.perf_counter()
            for _ in range(300):
                net(t1, a1)
            lat1 = (time.perf_counter() - s) / 300 * 1000
            s = time.perf_counter()
            for _ in range(20):
                net(tb, ab)
            thr = 256 * 20 / (time.perf_counter() - s)
        p = sum(q.numel() for q in net.parameters())
        rows[m] = {"params_M": p / 1e6, "size_MB": p * 4 / 2 ** 20, "lat_ms": lat1, "throughput": thr}
    NUM["complexity"] = rows
    lines = ["\\begin{tabular}{lcccc}", "\\toprule",
             "Model & Trainable params (M) & Size (MB) & Latency (ms/clip) & Throughput (clips/s) \\\\", "\\midrule"]
    for m in MODES:
        r = rows[m]
        lines.append(f"{NAME[m]} & {r['params_M']:.2f} & {r['size_MB']:.1f} & {r['lat_ms']:.2f} & {r['throughput']:,.0f} \\\\".replace(",", "{,}"))
    lines += ["\\midrule",
              "\\multicolumn{5}{l}{\\footnotesize Frozen encoders shared by all models: Bangla-BERT $\\approx$164\\,M, Wav2Vec2-base $\\approx$95\\,M parameters.} \\\\",
              "\\bottomrule", "\\end{tabular}"]
    tex_write("tab_complexity", "\n".join(lines))


def main():
    """Steps can run separately (low-RAM machines); numbers are merged into paper_numbers.json."""
    global PREVIEW
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview_dir", default=None)
    ap.add_argument("--steps", default="diagrams,data,rep,complexity",
                    help="comma list of: diagrams, data, rep, complexity")
    args = ap.parse_args()
    steps = set(args.steps.split(","))
    if args.preview_dir:
        PREVIEW = Path(args.preview_dir); PREVIEW.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(exist_ok=True); TAB.mkdir(exist_ok=True)
    out = HERE / "paper_numbers.json"
    if out.exists():
        NUM.update(json.loads(out.read_text(encoding="utf-8")))
    if "diagrams" in steps:
        fig_framework(); fig_fusion_operators(); fig_pipeline()
    if steps & {"data", "rep"}:
        df, labels, groups, test_idx, te_t, te_a, metas = load_everything()
        y = labels[test_idx]; grp = groups[test_idx]
        NUM["test_n"] = int(len(test_idx)); NUM["test_sentences"] = int(len(np.unique(grp)))
        if "data" in steps:
            sid = dataset_assets(df)
            probs, feats, models = model_outputs(te_t, te_a)
            preds = results_assets(y, probs, metas, grp)
            complementarity_and_fairness(y, preds, df, test_idx, sid, grp)
            error_analysis(y, preds, df, test_idx)
            del probs, feats, models
        if "rep" in steps:
            global MODES
            keep = MODES
            MODES = ["full_model", "concat_fusion"]
            _, feats, models = model_outputs(te_t, te_a)
            MODES = keep
            representation_assets(y, feats, te_t, te_a, models)
    if "complexity" in steps:
        complexity_assets()
    out.write_text(json.dumps(NUM, indent=1, ensure_ascii=False), encoding="utf-8")
    print("[done] paper_numbers.json written")


if __name__ == "__main__":
    main()
