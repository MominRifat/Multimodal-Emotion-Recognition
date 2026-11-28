"""
Schematic figures of the Data in Brief article (architecture, workflow, directory structure).
Data figures (statistics, results) come from make_paper_assets.py.
    python make_dib_figures.py [--preview_dir DIR]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle

FIG = Path(__file__).resolve().parent.parent / "figures"
PREVIEW = None
W = 6.7  # A4 text width (inches) with 2 cm margins

plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
                     "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})

INK, MUTE, LINE = "#1F2933", "#52606D", "#7B8794"
BLUE, BLUE_BG, BLUE_LT = "#1F6FB2", "#EAF2FB", "#D4E5F7"
ORNG, ORNG_BG, ORNG_LT = "#C96A00", "#FDF3E6", "#FBE2C0"
ACC, ACC_BG = "#C0392B", "#FDECEA"
GRN = "#1E8449"
GREY_BG = "#F4F5F7"


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    if PREVIEW:
        fig.savefig(PREVIEW / f"{name}.png", dpi=130)
    plt.close(fig)
    print("[fig]", name)


def rbox(ax, x, y, w, h, fc, ec, lw=1.0, ls="-", r=0.015, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                linestyle=ls, zorder=z))


def txt(ax, x, y, s, fs=7, c=INK, w="normal", ha="center", va="center", style="normal", z=5, ls=1.2):
    ax.text(x, y, s, fontsize=fs, color=c, fontweight=w, ha=ha, va=va, style=style, zorder=z, linespacing=ls)


def arr(ax, x0, y0, x1, y1, c=LINE, lw=1.0, rad=0.0, z=3):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=z,
                arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, mutation_scale=8, shrinkA=0, shrinkB=0,
                                connectionstyle=f"arc3,rad={rad}"))


# --------------------------------------------------------------------------- architecture
def fig_architecture():
    fig = plt.figure(figsize=(W, 3.35))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    yT, yA, h = 0.60, 0.15, 0.25          # lane box positions
    # lane bands
    rbox(ax, 0.005, yT - 0.035, 0.36, h + 0.07, BLUE_BG, "none", r=0.02, z=0)
    rbox(ax, 0.005, yA - 0.035, 0.36, h + 0.07, ORNG_BG, "none", r=0.02, z=0)
    txt(ax, 0.017, yT + h / 2, "TEXT", fs=6.5, c=BLUE, w="bold", z=6)
    ax.texts[-1].set_rotation(90)
    txt(ax, 0.017, yA + h / 2, "SPEECH", fs=6.5, c=ORNG, w="bold", z=6)
    ax.texts[-1].set_rotation(90)
    # group frames
    rbox(ax, 0.192, 0.075, 0.170, 0.86, "none", LINE, lw=0.8, ls=(0, (3, 2)), r=0.02, z=1)
    txt(ax, 0.277, 0.965, "Frozen encoders (cached once)", fs=6.6, c=MUTE, w="bold")
    rbox(ax, 0.378, 0.075, 0.617, 0.86, "none", ACC, lw=0.9, ls=(0, (3, 2)), r=0.02, z=1)
    txt(ax, 0.686, 0.965, "Trainable fusion network", fs=6.6, c=ACC, w="bold")

    # inputs with icons
    for y, col, lt, title, sub in [(yT, BLUE, BLUE_LT, "Bangla sentence", "transcript"),
                                   (yA, ORNG, ORNG_LT, "Speech clip", "waveform")]:
        rbox(ax, 0.035, y, 0.135, h, "white", col, lw=1.1)
        if col == BLUE:
            for k, ln in enumerate([0.085, 0.07, 0.08]):
                ax.plot([0.062, 0.062 + ln], [y + 0.165 - k * 0.028] * 2, color=lt, lw=2.6, solid_capstyle="round", zorder=4)
        else:
            xs = np.linspace(0.055, 0.15, 160)
            env = np.exp(-((xs - 0.1) ** 2) / 0.0012)
            ax.plot(xs, y + 0.135 + 0.045 * env * np.sin(xs * 420), color=col, lw=0.9, zorder=4)
        txt(ax, 0.1025, y + 0.075, title, fs=6.8, w="bold")
        txt(ax, 0.1025, y + 0.035, sub, fs=6.0, c=MUTE)
    # encoders
    rbox(ax, 0.205, yT, 0.145, h, GREY_BG, LINE, lw=0.9, ls=(0, (3, 2)))
    txt(ax, 0.2775, yT + 0.19, "Bangla-BERT", fs=7, w="bold")
    txt(ax, 0.2775, yT + 0.125, "12 layers, frozen", fs=6.0, c=MUTE)
    txt(ax, 0.2775, yT + 0.06, "pooled output, 768-d", fs=6.0)
    rbox(ax, 0.205, yA, 0.145, h, GREY_BG, LINE, lw=0.9, ls=(0, (3, 2)))
    txt(ax, 0.2775, yA + 0.19, "Wav2Vec2-base", fs=7, w="bold")
    txt(ax, 0.2775, yA + 0.125, "CNN + 12 layers", fs=6.0, c=MUTE)
    txt(ax, 0.2775, yA + 0.06, "mean-pooled, 768-d", fs=6.0)
    arr(ax, 0.170, yT + h / 2, 0.205, yT + h / 2, c=BLUE, lw=1.1)
    arr(ax, 0.170, yA + h / 2, 0.205, yA + h / 2, c=ORNG, lw=1.1)
    # projections
    for y, col, nm, sym in [(yT, BLUE, "Text projection", "$\\tilde{\\mathbf{t}}\\in\\mathbb{R}^{768}$"),
                            (yA, ORNG, "Audio projection", "$\\tilde{\\mathbf{a}}\\in\\mathbb{R}^{768}$")]:
        rbox(ax, 0.392, y, 0.128, h, "white", col, lw=1.1)
        txt(ax, 0.456, y + 0.19, nm, fs=6.6, w="bold")
        txt(ax, 0.456, y + 0.125, "LN, Linear, GELU", fs=6.0, c=MUTE)
        txt(ax, 0.456, y + 0.06, sym, fs=6.3)
        arr(ax, 0.350, y + h / 2, 0.392, y + h / 2, c=col, lw=1.1)
    txt(ax, 0.456, 0.50, "training only:\nnoise $\\sigma$=0.05, dropout 0.25,\nmodality dropout 15% / 15%",
        fs=5.4, c=MUTE, style="italic")
    # fusion card
    fx, fw = 0.548, 0.205
    rbox(ax, fx, 0.11, fw, 0.79, "white", ACC, lw=1.2)
    txt(ax, fx + fw / 2, 0.855, "Fusion operator $\\Phi$", fs=7, w="bold", c=ACC)
    cards = [("Concatenation", "$[\\tilde{\\mathbf{t}};\\tilde{\\mathbf{a}}]\\in\\mathbb{R}^{1536}$", True),
             ("Late fusion", "$(\\mathbf{z}_t+\\mathbf{z}_a)/2$", False),
             ("Bi-dir. cross-attention", "8 heads, residual, FFN", False),
             ("Unimodal baselines", "$\\tilde{\\mathbf{t}}$ only, $\\tilde{\\mathbf{a}}$ only", False)]
    for k, (t1, t2, best) in enumerate(cards):
        y0 = 0.665 - k * 0.165
        rbox(ax, fx + 0.012, y0, fw - 0.024, 0.135, ACC_BG if best else GREY_BG, ACC if best else "#CBD2D9",
             lw=1.1 if best else 0.6, r=0.012)
        txt(ax, fx + fw / 2, y0 + 0.088, t1 + ("  (best)" if best else ""), fs=6.4, w="bold", c=ACC if best else INK)
        txt(ax, fx + fw / 2, y0 + 0.040, t2, fs=6.0, c=INK if best else MUTE)
    arr(ax, 0.520, yT + h / 2, fx, 0.64, c=BLUE, lw=1.1)
    arr(ax, 0.520, yA + h / 2, fx, 0.36, c=ORNG, lw=1.1)
    # head
    hx = 0.785
    rbox(ax, hx, 0.33, 0.098, 0.34, GREY_BG, LINE, lw=0.9)
    txt(ax, hx + 0.049, 0.60, "MLP head", fs=6.8, w="bold")
    txt(ax, hx + 0.049, 0.50, "$d\\rightarrow512$\n$\\rightarrow128\\rightarrow3$", fs=6.0)
    txt(ax, hx + 0.049, 0.385, "LN, GELU,\ndropout 0.5", fs=5.5, c=MUTE)
    arr(ax, fx + fw, 0.50, hx, 0.50, c=LINE, lw=1.1)
    # output pills
    ox = 0.905
    txt(ax, ox + 0.0425, 0.70, "softmax", fs=6.0, c=MUTE, style="italic")
    for k, (lab, col) in enumerate([("Negative", ACC), ("Neutral", "#7B8794"), ("Positive", GRN)]):
        y0 = 0.585 - k * 0.12
        rbox(ax, ox, y0, 0.085, 0.085, col, col, r=0.03)
        txt(ax, ox + 0.0425, y0 + 0.0425, lab, fs=6.0, c="white", w="bold")
    arr(ax, hx + 0.098, 0.50, ox, 0.50, c=LINE, lw=1.1)
    save(fig, "fig_architecture")


# --------------------------------------------------------------------------- workflow
def fig_workflow():
    fig = plt.figure(figsize=(W, 2.55))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    row1 = [("Script design", "2,100 sentences\n700 per class"),
            ("Recording", "12 native speakers\nread every sentence"),
            ("Decoding & audit", "25,199 clips: duration,\nsampling rate, channels"),
            ("Linking & labels", "file serial ID $\\rightarrow$\nscript row $\\rightarrow$ label")]
    row2 = [("Feature extraction", "frozen Bangla-BERT\n+ Wav2Vec2, cached"),
            ("Grouped split", "80/20 hold-out\n+ grouped 5-fold CV"),
            ("Training", "2 unimodal +\n3 fusion models"),
            ("Evaluation", "held-out test, McNemar,\nbootstrap intervals")]
    bw, bh, gap = 0.205, 0.30, 0.042
    xs = [0.02 + i * (bw + gap) for i in range(4)]
    y1, y2 = 0.56, 0.08
    rbox(ax, 0.005, y1 - 0.06, 0.99, bh + 0.13, BLUE_BG, "none", r=0.02, z=0)
    rbox(ax, 0.005, y2 - 0.06, 0.99, bh + 0.13, ORNG_BG, "none", r=0.02, z=0)
    txt(ax, 0.012, y1 + bh + 0.045, "Data collection and curation", fs=6.6, c=BLUE, w="bold", ha="left")
    txt(ax, 0.012, y2 + bh + 0.045, "Technical validation", fs=6.6, c=ORNG, w="bold", ha="left")

    def step(x, y, n, title, sub, col):
        rbox(ax, x, y, bw, bh, "white", col, lw=1.0)
        ax.add_patch(Circle((x + 0.025, y + bh - 0.06), 0.022, fc=col, ec="none", zorder=4,
                            transform=ax.transData))
        txt(ax, x + 0.025, y + bh - 0.06, str(n), fs=6.6, c="white", w="bold")
        txt(ax, x + 0.055, y + bh - 0.06, title, fs=6.8, w="bold", ha="left")
        txt(ax, x + bw / 2, y + 0.10, sub, fs=6.1, c=MUTE)
    for i, (t, s) in enumerate(row1):
        step(xs[i], y1, i + 1, t, s, BLUE)
        if i < 3:
            arr(ax, xs[i] + bw, y1 + bh / 2, xs[i + 1], y1 + bh / 2, c=BLUE, lw=1.1)
    for i, (t, s) in enumerate(row2):
        step(xs[i], y2, i + 5, t, s, ORNG)
        if i < 3:
            arr(ax, xs[i] + bw, y2 + bh / 2, xs[i + 1], y2 + bh / 2, c=ORNG, lw=1.1)
    # connector from step 4 down-left to step 5
    ymid = (y1 + y2 + bh) / 2 - 0.005
    ax.plot([xs[3] + bw / 2, xs[3] + bw / 2, xs[0] + bw / 2], [y1, ymid, ymid], color=LINE, lw=1.0, zorder=3)
    arr(ax, xs[0] + bw / 2, ymid, xs[0] + bw / 2, y2 + bh, c=LINE, lw=1.0)
    save(fig, "fig_workflow")


# --------------------------------------------------------------------------- directory structure
def fig_directory():
    fig = plt.figure(figsize=(W, 2.45))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    mono = {"family": "DejaVu Sans Mono"}
    # (tree prefix, name, comment, is_folder)
    panels = [
        (0.005, 0.505, "(a) Audio archive", [
            ("", "audio/", "", True),
            ("├── ", "S01/", "", True),
            ("│   ├── ", "Negative/", "Neg_si_0001 ... Neg_si_0700", True),
            ("│   ├── ", "Neutral/", "Neu_si_0001 ... Neu_si_0700", True),
            ("│   └── ", "Positive/", "Pos_si_0001 ... Pos_si_0700", True),
            ("├── ", "S02/ ... S11/", "same structure", True),
            ("└── ", "S12/", "same structure", True),
        ]),
        (0.515, 0.48, "(b) Metadata and script", [
            ("", "metadata/", "", True),
            ("├── ", "sentence_script.xlsx", "", False),
            ("│       ", "", "3 sheets: Sentence_id, Text, Sentiment", False),
            ("├── ", "audio_metadata.csv", "", False),
            ("│       ", "", "one row per recording (Table 3)", False),
            ("└── ", "multimodal_index.csv", "", False),
            ("        ", "", "text, audio path, label, speaker, sentence ID", False),
        ]),
    ]
    for x0, w0, title, rows in panels:
        rbox(ax, x0, 0.02, w0, 0.96, GREY_BG, "#CBD2D9", lw=0.8, r=0.02, z=0)
        txt(ax, x0 + 0.015, 0.915, title, fs=7, w="bold", ha="left")
        y = 0.80
        for prefix, name, comment, folder in rows:
            fs = 6.3
            t = ax.text(x0 + 0.02, y, prefix, fontsize=fs, color=LINE, va="center", fontdict=mono, zorder=5)
            # place name and comment right after the prefix (monospace: width per char is constant)
            cw = 0.0078  # axes-fraction width of one monospace character at fs 6.3 on a 6.7-inch figure
            xn = x0 + 0.02 + len(prefix) * cw
            if name:
                ax.text(xn, y, name, fontsize=fs, color=BLUE if folder else INK, fontweight="bold" if folder else "normal",
                        va="center", fontdict=mono, zorder=5)
            if comment:
                xc = xn + (len(name) + 2) * cw if name else xn
                ax.text(xc, y, comment, fontsize=5.8, color=MUTE, va="center", fontdict=mono, zorder=5)
            y -= 0.105
    txt(ax, 0.255, 0.075, "*.mp3 / *.m4a, one file per sentence", fs=5.8, c=MUTE, style="italic")
    save(fig, "fig_directory")


def main():
    global PREVIEW
    ap = argparse.ArgumentParser(); ap.add_argument("--preview_dir", default=None)
    a = ap.parse_args()
    if a.preview_dir:
        PREVIEW = Path(a.preview_dir); PREVIEW.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(exist_ok=True)
    fig_architecture(); fig_workflow(); fig_directory()


if __name__ == "__main__":
    main()
