"""
Builds the paper's results from finished training runs (no training, no feature extraction):

  results/results_table.md / .csv / .tex   main comparison table (CV mean ± std + held-out test)
  results/per_class_f1.md / .csv           per-class F1 on the held-out test set
  results/mcnemar.md / .csv                paired McNemar tests: full_model vs every other model
  attention_heatmap_full_model.png         re-drawn with neutral sub-space labels

Run after run_remaining_modes.ps1 has finished:
    python make_results.py
Only one script should use the RAM at a time: do not run this while train.py is running.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import train as T  # noqa: E402

MODES = ["text_only", "audio_only", "concat_fusion", "late_fusion", "full_model"]
NAMES = {
    "text_only": "Text only (Bangla-BERT)",
    "audio_only": "Audio only (Wav2Vec2)",
    "concat_fusion": "Concatenation fusion",
    "late_fusion": "Late fusion",
    "full_model": "Cross-attention fusion (proposed)",
}
OUT = ROOT / "results"


def md_table(frame: pd.DataFrame) -> str:
    """Markdown pipe table without the optional 'tabulate' dependency."""
    cols = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, r in frame.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r.tolist()) + " |")
    return "\n".join(lines) + "\n"


def load_meta(mode: str) -> Optional[dict]:
    path = ROOT / f"multimodal_metadata_{mode}.json"
    if not path.exists() and mode == "full_model":
        legacy = ROOT / "multimodal_metadata.json"  # written by runs made before per-mode names
        if legacy.exists():
            path = legacy
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("ablation_mode") != mode or meta.get("split_strategy", "sentence_disjoint") != "sentence_disjoint":
        print(f"[Skip] {path.name} is not a sentence_disjoint {mode} run.")
        return None
    return meta


def held_out_test_indices(df: pd.DataFrame, label_col: str, labels: np.ndarray, seed: int = 42, test_size: float = 0.2) -> np.ndarray:
    """Re-creates exactly the held-out test split train.py uses for sentence_disjoint."""
    groups = (df[label_col].astype(str) + "_" + df["sentence_id"].astype(str)).values
    n_test_splits = max(2, int(round(1.0 / test_size)))
    cv = StratifiedGroupKFold(n_splits=n_test_splits, shuffle=True, random_state=seed)
    _, test_idx = next(cv.split(np.arange(len(labels)), labels, groups))
    return test_idx


def count_params(mode: str) -> int:
    model = T.CrossAttentionSentimentClassifier(num_classes=3, ablation_mode=mode)
    return sum(p.numel() for p in model.parameters())


def predict(model, text_embs, audio_embs, batch: int = 256) -> np.ndarray:
    preds = []
    with torch.no_grad():
        for i in range(0, len(text_embs), batch):
            t = torch.tensor(text_embs[i:i + batch])
            a = torch.tensor(audio_embs[i:i + batch])
            preds.append(torch.argmax(model(t, a), dim=1).numpy())
    return np.concatenate(preds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip_heatmap", action="store_true", help="Do not redraw the full_model heatmap")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)

    metas: Dict[str, dict] = {m: meta for m in MODES if (meta := load_meta(m)) is not None}
    missing = [m for m in MODES if m not in metas]
    if missing:
        print(f"[Warning] No finished run found for: {missing}. They are left out of the tables.")
    if not metas:
        sys.exit("No results found. Run train.py / run_remaining_modes.ps1 first.")

    # Rebuild the data order + held-out split train.py used
    df, text_col, audio_col, label_col = T.discover_and_prepare_dataset(ROOT / "data")
    labels = LabelEncoder().fit_transform(df[label_col]).astype(np.int64)
    class_names = sorted(df[label_col].unique().tolist())
    test_idx = held_out_test_indices(df, label_col, labels)
    print(f"[Split] Held-out test set re-created: {len(test_idx)} samples")

    # Sanity check: the re-created split must equal the one saved by newer runs
    for m, meta in metas.items():
        if meta.get("eval_indices") is not None and len(meta["eval_indices"]) == len(test_idx):
            same = np.array_equal(np.array(meta["eval_indices"]), test_idx)
            print(f"[Split check] {m}: {'identical' if same else 'DIFFERENT (comparison invalid!)'}")
            if not same:
                sys.exit("Re-created test split does not match saved run. Stop.")

    # Test predictions per mode. Older full_model runs did not save them: recompute from its checkpoint.
    preds: Dict[str, np.ndarray] = {}
    cache = None
    for m, meta in metas.items():
        if meta.get("eval_y_pred") is not None and len(meta["eval_y_pred"]) == len(test_idx):
            preds[m] = np.array(meta["eval_y_pred"])
            continue
        ckpt = ROOT / f"multimodal_best_model_{m}.pth"
        if m == "full_model" and not ckpt.exists():
            ckpt = ROOT / "multimodal_best_model.pth"
        if not ckpt.exists():
            print(f"[Warning] {m}: no saved predictions and no checkpoint; left out of McNemar.")
            continue
        if cache is None:
            cache = np.load(str(ROOT / "data" / "multimodal_features_cache.npz"))
            if not np.array_equal(cache["labels"], labels):
                sys.exit("Feature cache labels do not match the CSV. Stop.")
        model = T.CrossAttentionSentimentClassifier(num_classes=3, dropout=0.0, ablation_mode=m)
        model.load_state_dict(torch.load(str(ckpt), map_location="cpu"))
        model.eval()
        p = predict(model, cache["text_embeddings"][test_idx], cache["audio_embeddings"][test_idx])
        acc = accuracy_score(labels[test_idx], p)
        saved = (meta.get("test_metrics") or {}).get("accuracy")
        print(f"[Recompute] {m}: test acc {acc * 100:.2f}% (logged by train.py: {saved * 100 if saved else float('nan'):.2f}%)")
        if saved is not None and abs(acc - saved) > 1e-6:
            sys.exit(f"{m}: recomputed accuracy differs from the logged one. Stop.")
        preds[m] = p

    # ---- Main table ----
    rows = []
    for m in MODES:
        if m not in metas:
            continue
        mt, tm = metas[m]["metrics"], metas[m].get("test_metrics") or {}
        rows.append({
            "Model": NAMES[m],
            "Mode": m,
            "Trainable params (M)": f"{count_params(m) / 1e6:.2f}",
            "CV Accuracy (%)": f"{mt['accuracy'] * 100:.2f} ± {mt['std_accuracy'] * 100:.2f}",
            "CV Macro-F1 (%)": f"{mt['macro_f1'] * 100:.2f} ± {mt['std_macro_f1'] * 100:.2f}",
            "Test Accuracy (%)": f"{tm['accuracy'] * 100:.2f}" if tm else "",
            "Test Macro-F1 (%)": f"{tm['macro_f1'] * 100:.2f}" if tm else "",
            "Test Precision (%)": f"{tm['macro_precision'] * 100:.2f}" if tm else "",
            "Test Recall (%)": f"{tm['macro_recall'] * 100:.2f}" if tm else "",
        })
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "results_table.csv", index=False, encoding="utf-8")
    (OUT / "results_table.md").write_text(md_table(table), encoding="utf-8")
    tex_cols = ["Model", "Trainable params (M)", "CV Accuracy (%)", "CV Macro-F1 (%)", "Test Accuracy (%)", "Test Macro-F1 (%)"]
    tex = table[tex_cols].to_latex(index=False, escape=True, column_format="lrcccc").replace("±", "$\\pm$")
    (OUT / "results_table.tex").write_text(tex, encoding="utf-8")
    print("\n=== Main results (sentence-disjoint, 5-fold CV + held-out test) ===")
    print(table.drop(columns=["Mode"]).to_string(index=False))

    # ---- Per-class F1 on held-out test ----
    pc_rows = []
    for m, p in preds.items():
        f1s = f1_score(labels[test_idx], p, average=None, labels=[0, 1, 2])
        pc_rows.append({"Model": NAMES[m], **{f"F1 {c} (%)": round(v * 100, 2) for c, v in zip(class_names, f1s)}})
    if pc_rows:
        pc = pd.DataFrame(pc_rows)
        pc.to_csv(OUT / "per_class_f1.csv", index=False, encoding="utf-8")
        (OUT / "per_class_f1.md").write_text(md_table(pc), encoding="utf-8")
        print("\n=== Per-class F1 on held-out test ===")
        print(pc.to_string(index=False))

    # ---- McNemar: reference model vs every other model (exact binomial, Holm-corrected) ----
    # Done twice: for the proposed full model, and for whichever model has the best CV accuracy.
    y = labels[test_idx]
    best_cv = max(metas, key=lambda m: metas[m]["metrics"]["accuracy"])
    references = ["full_model"] + ([best_cv] if best_cv != "full_model" else [])
    for ref in references:
        if ref not in preds:
            print(f"[Info] {ref} predictions unavailable: McNemar skipped.")
            continue
        ok_ref = preds[ref] == y
        mc_rows = []
        for m in MODES:
            if m == ref or m not in preds:
                continue
            ok_other = preds[m] == y
            b = int(np.sum(ok_ref & ~ok_other))   # reference right, other wrong
            c = int(np.sum(~ok_ref & ok_other))   # reference wrong, other right
            p = binomtest(b, b + c, 0.5).pvalue if (b + c) > 0 else 1.0
            mc_rows.append({"Compared with": NAMES[m], f"{ref} right / other wrong": b,
                            f"{ref} wrong / other right": c, "p-value": p})
        if not mc_rows:
            continue
        mc = pd.DataFrame(mc_rows).sort_values("p-value").reset_index(drop=True)
        k = len(mc)
        holm, running = [], 0.0
        for i, pv in enumerate(mc["p-value"]):
            running = max(running, min(1.0, (k - i) * pv))
            holm.append(running)
        mc["Holm-adjusted p"] = holm
        mc["Significant (0.05)"] = np.where(mc["Holm-adjusted p"] < 0.05, "yes", "no")
        mc["p-value"] = mc["p-value"].map(lambda v: f"{v:.2e}")
        mc["Holm-adjusted p"] = mc["Holm-adjusted p"].map(lambda v: f"{v:.2e}")
        stem = "mcnemar" if ref == "full_model" else f"mcnemar_{ref}"
        mc.to_csv(OUT / f"{stem}.csv", index=False, encoding="utf-8")
        (OUT / f"{stem}.md").write_text(md_table(mc), encoding="utf-8")
        print(f"\n=== McNemar tests on held-out test ({NAMES[ref]} vs others) ===")
        print(mc.to_string(index=False))

    # ---- Redraw full_model heatmap with neutral labels ----
    if not args.skip_heatmap and "full_model" in metas:
        ckpt = ROOT / "multimodal_best_model_full_model.pth"
        if not ckpt.exists():
            ckpt = ROOT / "multimodal_best_model.pth"
        if ckpt.exists():
            if cache is None:
                cache = np.load(str(ROOT / "data" / "multimodal_features_cache.npz"))
            model = T.CrossAttentionSentimentClassifier(num_classes=3, dropout=0.0, ablation_mode="full_model")
            model.load_state_dict(torch.load(str(ckpt), map_location="cpu"))
            model.eval()
            sub = test_idx
            if len(sub) > 2500:  # same subset rule as train.py
                sub = np.sort(np.random.default_rng(42).choice(sub, size=2500, replace=False))
            mats = []
            with torch.no_grad():
                for i in range(0, len(sub), 256):
                    ids = sub[i:i + 256]
                    att = model.get_attention_weights(torch.tensor(cache["text_embeddings"][ids]),
                                                      torch.tensor(cache["audio_embeddings"][ids]))
                    mats.append(att.numpy())
            T.plot_attention_heatmap(np.concatenate(mats).mean(axis=0), ROOT / "attention_heatmap_full_model.png",
                                     title="Cosine Affinity Between Text and Audio Embedding Sub-spaces")

    print(f"\n[Done] Tables written to {OUT}")


if __name__ == "__main__":
    main()
