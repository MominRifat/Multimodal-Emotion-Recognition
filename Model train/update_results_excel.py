"""
Builds ../Bangla_Multimodal_Sentiment_Result_Excel.xlsx from every training run.

Called automatically at the end of train.py; can also be run by hand:
    python update_results_excel.py

Inputs (read-only):
  runs_history.jsonl                  one line per training run (appended by train.py, never overwritten)
  multimodal_metadata_<run_tag>.json  latest run of each model: test predictions for paired statistics
  data/bangla_multimodal_dataset.csv  speakers and sentence ids of the test items
  ../dataset_audio_metrics.csv        per-file audio statistics
  ../Paper_LaTeX/scripts/paper_numbers.json  (optional) extra analyses from the paper script
"""
import datetime
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "Bangla_Multimodal_Sentiment_Result_Excel.xlsx"
ORDER = ["text_only", "audio_only", "late_fusion", "full_model", "concat_fusion"]
NAME = {"text_only": "Text only (Bangla-BERT)", "audio_only": "Audio only (Wav2Vec2)", "late_fusion": "Late fusion",
        "full_model": "Cross-attention fusion", "concat_fusion": "Concatenation fusion"}
CLS = ["Negative", "Neutral", "Positive"]
FONT = "Arial"
HFILL = PatternFill("solid", start_color="1F4E78")
BEST = PatternFill("solid", start_color="FCE4D6")
_thin = Side(style="thin", color="BFBFBF")
BOX = Border(left=_thin, right=_thin, top=_thin, bottom=_thin)


def nice(tag):
    base = next((m for m in ORDER if tag == m or tag.startswith(m + "_")), tag)
    suffix = tag[len(base):].replace("_", " ").strip()
    return NAME.get(base, base) + (f" [{suffix}]" if suffix else "")


def mode_rank(tag):
    base = next((m for m in ORDER if tag == m or tag.startswith(m + "_")), tag)
    return (ORDER.index(base) if base in ORDER else 99, tag)


class Book:
    def __init__(self):
        self.wb = Workbook()
        self.wb.remove(self.wb.active)

    def sheet(self, title, header, rows, widths=None, note=None, highlight=None, fmt=None):
        ws = self.wb.create_sheet(title)
        r0 = 1
        if note:
            ws.cell(1, 1, note).font = Font(name=FONT, italic=True, size=9, color="595959")
            r0 = 3
        for j, h in enumerate(header, 1):
            c = ws.cell(r0, j, h)
            c.font = Font(name=FONT, bold=True, color="FFFFFF")
            c.fill = HFILL
            c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            c.border = BOX
        for i, row in enumerate(rows, r0 + 1):
            for j, v in enumerate(row, 1):
                c = ws.cell(i, j, v)
                c.font = Font(name=FONT, size=10)
                c.border = BOX
                if (isinstance(v, (int, float)) and not isinstance(v, bool)) or (isinstance(v, str) and v.startswith("=")):
                    c.alignment = Alignment(horizontal="center")
                    if fmt and j in fmt:
                        c.number_format = fmt[j]
            if highlight and highlight(row):
                for j in range(1, len(row) + 1):
                    ws.cell(i, j).fill = BEST
        ws.row_dimensions[r0].height = 32
        for j in range(1, len(header) + 1):
            ws.column_dimensions[get_column_letter(j)].width = widths[j - 1] if widths and j <= len(widths) else 14
        ws.freeze_panes = ws.cell(r0 + 1, 2)
        return ws, r0


def load_runs():
    path = HERE / "runs_history.jsonl"
    runs = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                runs.append(json.loads(line))
    runs.sort(key=lambda r: r.get("run_started") or "")
    for i, r in enumerate(runs, 1):
        r["run_id"] = i
    return runs


def main():
    runs = load_runs()
    if not runs:
        print("[Results Excel] runs_history.jsonl is empty; nothing to write.")
        return
    latest = {}
    for r in runs:
        latest[r["run_tag"]] = r
    tags = sorted(latest, key=mode_rank)
    metas = {}
    for t in tags:
        p = HERE / f"multimodal_metadata_{t}.json"
        if p.exists():
            metas[t] = json.loads(p.read_text(encoding="utf-8"))
    df = pd.read_csv(HERE / "data" / "bangla_multimodal_dataset.csv")
    pct = lambda x: round(float(x) * 100, 2)
    B = Book()

    # ---------- README ----------
    ws = B.wb.create_sheet("README")
    best_tag = max((t for t in tags if latest[t]["split_strategy"] == "sentence_disjoint"),
                   key=lambda t: latest[t]["metrics"]["accuracy"], default=tags[0])
    bt = latest[best_tag]
    lines = [("Bangla Multimodal Sentiment Analysis - Results (updated automatically after every training run)", True),
             (f"Last updated: {datetime.datetime.now():%Y-%m-%d %H:%M}   |   Training runs recorded: {len(runs)}", False),
             (f"Best model by CV accuracy (sentence-disjoint): {nice(best_tag)} - CV {pct(bt['metrics']['accuracy'])} "
              f"+/- {pct(bt['metrics']['std_accuracy'])}%, test accuracy {pct(bt['test_metrics']['accuracy'])}%, "
              f"test macro-F1 {pct(bt['test_metrics']['macro_f1'])}%", True),
             ("", False),
             ("1_Latest_Summary: latest run of each model      2_All_Runs: every run ever trained (one row per run)", False),
             ("3_All_Runs_Folds: every fold of every run      4_Latest_Folds: folds of the latest runs, with mean/SD formulas", False),
             ("5_PerClass_Test / 6_PerClass_CV / 7_Confusion_Test: per-class results of the latest runs", False),
             ("8_McNemar / 9_Bootstrap_CI: paired statistics between the latest runs on the same test set", False),
             ("10_Speaker / 11_Gender: test accuracy per speaker and gender", False),
             ("12_Epoch_History: every epoch of every fold of every run", False),
             ("13_Dataset_Speakers and A_* sheets: dataset statistics and extra paper analyses", False),
             ("", False),
             ("Values are percentages unless stated otherwise. Source files: Model train/runs_history.jsonl and multimodal_metadata_<model>.json.", False)]
    for i, (t, b) in enumerate(lines, 1):
        ws.cell(i, 1, t).font = Font(name=FONT, bold=b, size=14 if i == 1 else 10)
    ws.column_dimensions["A"].width = 130

    # ---------- 1. Latest summary ----------
    rows = []
    for t in tags:
        r = latest[t]
        mt, tm = r["metrics"], r["test_metrics"] or {}
        rows.append([nice(t), r["split_strategy"], r.get("run_started", ""), pct(mt["accuracy"]), pct(mt["std_accuracy"]),
                     pct(mt["macro_f1"]), pct(mt["std_macro_f1"]), pct(mt["macro_precision"]), pct(mt["macro_recall"]),
                     pct(tm.get("accuracy", np.nan)), pct(tm.get("macro_f1", np.nan)), pct(tm.get("macro_precision", np.nan)),
                     pct(tm.get("macro_recall", np.nan)), round(tm.get("loss", np.nan), 4), r["best_fold"]])
    B.sheet("1_Latest_Summary",
            ["Model", "Split", "Run started", "CV accuracy (%)", "CV acc. SD", "CV macro-F1 (%)", "CV F1 SD", "CV precision (%)",
             "CV recall (%)", "Test accuracy (%)", "Test macro-F1 (%)", "Test precision (%)", "Test recall (%)", "Test loss",
             "Best fold"], rows, [30, 16, 19] + [12] * 12,
            note="Latest run of each model. CV = 5-fold cross-validation (mean, population SD); Test = held-out set evaluated once.",
            highlight=lambda row: row[0] == nice(best_tag))

    # ---------- 2. All runs ----------
    rows = []
    for r in runs:
        mt, tm, hp = r["metrics"], r["test_metrics"] or {}, r.get("hyperparameters") or {}
        rows.append([r["run_id"], r.get("run_started", ""), nice(r["run_tag"]), r["split_strategy"], hp.get("epochs", ""),
                     hp.get("batch_size", ""), hp.get("lr", ""), hp.get("dropout", ""), hp.get("seed", ""),
                     pct(mt["accuracy"]), pct(mt["std_accuracy"]), pct(mt["macro_f1"]),
                     pct(tm.get("accuracy", np.nan)), pct(tm.get("macro_f1", np.nan)), r["best_fold"], r.get("run_minutes", "")])
    B.sheet("2_All_Runs", ["Run #", "Started", "Model", "Split", "Max epochs", "Batch", "LR", "Dropout", "Seed", "CV accuracy (%)",
                           "CV acc. SD", "CV macro-F1 (%)", "Test accuracy (%)", "Test macro-F1 (%)", "Best fold", "Minutes"],
            rows, [7, 19, 30, 16, 9, 8, 9, 9, 7, 12, 10, 12, 12, 12, 9, 9],
            note="Every training run, oldest first. A new row is added automatically each time train.py finishes.")

    # ---------- 3. All runs, every fold ----------
    rows = []
    for r in runs:
        for f in r["fold_metrics"]:
            rows.append([r["run_id"], nice(r["run_tag"]), r["split_strategy"], f["fold"], pct(f["accuracy"]), pct(f["macro_f1"]),
                         pct(f["macro_precision"]), pct(f["macro_recall"]), round(f["val_loss"], 4), f["best_epoch"],
                         f["stopped_epoch"], "yes" if f["fold"] == r["best_fold"] else ""])
    B.sheet("3_All_Runs_Folds", ["Run #", "Model", "Split", "Fold", "Val accuracy (%)", "Val macro-F1 (%)", "Val precision (%)",
                                 "Val recall (%)", "Val loss", "Best epoch", "Stopped at", "Used for test"],
            rows, [7, 30, 16, 6, 12, 12, 12, 12, 9, 9, 9, 10], note="Validation results of every fold of every run.")

    # ---------- 4. Latest folds with formulas ----------
    rows, spans = [], []
    for t in tags:
        start = len(rows)
        for f in latest[t]["fold_metrics"]:
            rows.append([nice(t), f["fold"], pct(f["accuracy"]), pct(f["macro_f1"]), pct(f["macro_precision"]),
                         pct(f["macro_recall"]), round(f["val_loss"], 4), f["best_epoch"], f["stopped_epoch"]])
        spans.append((t, start, len(rows) - 1))
    ws, r0 = B.sheet("4_Latest_Folds", ["Model", "Fold", "Val accuracy (%)", "Val macro-F1 (%)", "Val precision (%)",
                                        "Val recall (%)", "Val loss", "Best epoch", "Stopped at"], rows,
                     [30, 6, 12, 12, 12, 12, 9, 9, 9], note="Folds of the latest runs. The table below uses Excel formulas (AVERAGE, STDEVP).")
    rr = r0 + len(rows) + 2
    for j, h in enumerate(["Model", "Mean val accuracy", "SD val accuracy", "Mean val macro-F1", "SD val macro-F1"], 1):
        ws.cell(rr, j, h).font = Font(name=FONT, bold=True)
    for k, (t, a, b) in enumerate(spans, 1):
        a, b = r0 + 1 + a, r0 + 1 + b
        ws.cell(rr + k, 1, nice(t)).font = Font(name=FONT)
        for j, f in enumerate([f"=AVERAGE(C{a}:C{b})", f"=STDEVP(C{a}:C{b})", f"=AVERAGE(D{a}:D{b})", f"=STDEVP(D{a}:D{b})"], 2):
            c = ws.cell(rr + k, j, f)
            c.number_format = "0.00"
            c.font = Font(name=FONT)
            c.alignment = Alignment(horizontal="center")

    # ---------- 5/6. Per-class ----------
    def pc_rows(key):
        out = []
        for t in tags:
            cr = latest[t].get(key)
            if not cr:
                continue
            for k in CLS + ["macro avg", "weighted avg"]:
                if k in cr:
                    out.append([nice(t), k, pct(cr[k]["precision"]), pct(cr[k]["recall"]), pct(cr[k]["f1-score"]), int(cr[k]["support"])])
        return out
    B.sheet("5_PerClass_Test", ["Model", "Class", "Precision (%)", "Recall (%)", "F1 (%)", "Support"], pc_rows("classification_report"),
            [30, 14, 12, 12, 10, 9], note="Held-out test set, latest runs.")
    B.sheet("6_PerClass_CV", ["Model", "Class", "Precision (%)", "Recall (%)", "F1 (%)", "Support"], pc_rows("cv_classification_report"),
            [30, 14, 12, 12, 10, 9], note="Out-of-fold cross-validation predictions, latest runs.")

    # ---------- predictions of the latest runs ----------
    preds = {}
    for t, m in metas.items():
        if m.get("eval_y_pred") and m.get("eval_indices"):
            preds[t] = (np.array(m["eval_indices"]), np.array(m["eval_y_true"]), np.array(m["eval_y_pred"]))

    # ---------- 7. Confusion ----------
    rows = []
    for t in tags:
        if t not in preds:
            continue
        _, y, p = preds[t]
        cm = confusion_matrix(y, p, labels=[0, 1, 2])
        for i, k in enumerate(CLS):
            rows.append([nice(t), k, *[int(v) for v in cm[i]], round(cm[i, i] / max(cm[i].sum(), 1) * 100, 2)])
    B.sheet("7_Confusion_Test", ["Model", "True class", "Pred Negative", "Pred Neutral", "Pred Positive", "Recall (%)"], rows,
            [30, 12, 13, 13, 13, 11], note="Held-out test confusion matrices (rows = true class).")

    # ---------- 8/9. Paired statistics (only runs sharing the identical test set) ----------
    groups = {}
    for t, (idx, y, p) in preds.items():
        groups.setdefault(tuple(idx.tolist()), []).append(t)
    mc_rows, bs_rows = [], []
    for key, members in groups.items():
        members = sorted(members, key=mode_rank)
        if len(members) < 2:
            continue
        idx = np.array(key)
        y = preds[members[0]][1]
        ok = {t: preds[t][2] == y for t in members}
        pairs = [(a, b) for i, a in enumerate(members) for b in members[i + 1:]]
        pv = []
        for a, b in pairs:
            n10, n01 = int(np.sum(ok[a] & ~ok[b])), int(np.sum(~ok[a] & ok[b]))
            pv.append((a, b, n10, n01, binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0))
        order = np.argsort([x[4] for x in pv]); adj = [0.0] * len(pv); run_max = 0.0
        for rank, i in enumerate(order):
            run_max = max(run_max, min(1.0, (len(pv) - rank) * pv[i][4])); adj[i] = run_max
        for (a, b, n10, n01, p), h in zip(pv, adj):
            mc_rows.append([nice(a), nice(b), n10, n01, float(f"{p:.3e}"), float(f"{h:.3e}"), "yes" if h < 0.05 else "no",
                            round((ok[a].mean() - ok[b].mean()) * 100, 2)])
        # sentence-clustered bootstrap vs the best member
        best = max(members, key=lambda t: latest[t]["metrics"]["accuracy"])
        grp = (df["sentiment"].astype(str) + "_" + df["sentence_id"].astype(str)).values[idx]
        ug, inv = np.unique(grp, return_inverse=True)
        mem = [np.where(inv == g)[0] for g in range(len(ug))]
        rng = np.random.default_rng(42)
        reps = {t: [] for t in members}
        for _ in range(1000):
            sel = np.concatenate([mem[g] for g in rng.integers(0, len(ug), len(ug))])
            for t in members:
                reps[t].append(ok[best][sel].mean() - ok[t][sel].mean())
        for t in members:
            if t == best:
                continue
            lo, hi = np.percentile(reps[t], [2.5, 97.5]) * 100
            bs_rows.append([nice(best), nice(t), round((ok[best].mean() - ok[t].mean()) * 100, 2), round(lo, 2), round(hi, 2),
                            "yes" if lo > 0 else "no (CI includes 0)"])
    B.sheet("8_McNemar", ["Model A", "Model B", "A right / B wrong", "A wrong / B right", "p (exact McNemar)", "Holm-adjusted p",
                          "Significant (0.05)", "Acc. A - B (points)"], mc_rows, [30, 30, 12, 12, 13, 13, 11, 12],
            fmt={5: "0.00E+00", 6: "0.00E+00"}, note="Paired tests between latest runs evaluated on the identical test set.")
    B.sheet("9_Bootstrap_CI", ["Best model", "Compared model", "Acc. difference (points)", "95% CI low", "95% CI high",
                               "Robust"], bs_rows, [30, 30, 13, 11, 11, 18],
            note="Sentence-clustered bootstrap (test sentences resampled with all their recordings, 1,000 replicates, seed 42).")

    # ---------- 10/11. Speakers and gender ----------
    met = pd.read_csv(ROOT / "dataset_audio_metrics.csv")
    names = sorted(met.speaker.unique())
    sid = {s: f"S{i + 1:02d}" for i, s in enumerate(names)}
    gmap = met.drop_duplicates("speaker").set_index("speaker").gender.to_dict()
    ptags = [t for t in tags if t in preds]
    rows = []
    if ptags:
        idx0 = preds[ptags[0]][0]
        spk = df["speaker"].values[idx0]
        for s in sorted(set(spk), key=lambda s: sid.get(s, s)):
            mk = spk == s
            row = [sid.get(s, s), s, gmap.get(s, ""), int(mk.sum())]
            for t in ptags:
                ii, y, p = preds[t]
                row.append(round(accuracy_score(y[mk], p[mk]) * 100, 2) if np.array_equal(ii, idx0) else None)
            rows.append(row)
    B.sheet("10_Speaker", ["Speaker ID", "Speaker", "Gender", "Test items"] + [nice(t) + " acc. (%)" for t in ptags], rows,
            [9, 24, 9, 9] + [16] * len(ptags), note="Held-out test accuracy per speaker (latest runs).")
    rows = []
    if ptags:
        gen = np.array([gmap.get(s, "") for s in spk])
        for g in ["Male", "Female"]:
            mk = gen == g
            row = [g, int(len(set(spk[mk]))), int(mk.sum())]
            for t in ptags:
                _, y, p = preds[t]
                row += [round(accuracy_score(y[mk], p[mk]) * 100, 2), round(f1_score(y[mk], p[mk], average="macro") * 100, 2)]
            rows.append(row)
    hdr = ["Gender", "Speakers", "Test items"]
    for t in ptags:
        hdr += [nice(t) + " acc.", nice(t) + " F1"]
    B.sheet("11_Gender", hdr, rows, [9, 9, 9] + [14] * (2 * len(ptags)), note="Held-out test accuracy and macro-F1 by gender (%).")

    # ---------- 12. Epoch history ----------
    rows = []
    for r in runs:
        for h in r.get("fold_histories") or []:
            n = len(h.get("val_acc", []))
            for e in range(n):
                rows.append([r["run_id"], nice(r["run_tag"]), h["fold"], e + 1, round(h["train_loss"][e], 4),
                             round(h["train_acc"][e] * 100 if h["train_acc"][e] <= 1 else h["train_acc"][e], 2),
                             round(h["val_loss"][e], 4),
                             round(h["val_acc"][e] * 100 if h["val_acc"][e] <= 1 else h["val_acc"][e], 2),
                             h["lr"][e] if h.get("lr") and e < len(h["lr"]) and h["lr"][e] is not None else None])
    B.sheet("12_Epoch_History", ["Run #", "Model", "Fold", "Epoch", "Train loss", "Train acc. (%)", "Val loss", "Val acc. (%)",
                                 "Learning rate"], rows, [7, 30, 6, 7, 10, 12, 10, 12, 12],
            fmt={9: "0.000000"}, note="Every epoch of every fold of every recorded run.")

    # ---------- 13. Dataset ----------
    rows = []
    used = set(df["speaker"].unique())
    for s in names:
        d = met[met.speaker == s]
        rows.append([sid[s], s, d.gender.iloc[0], len(d), round(d.duration.sum() / 3600, 3), round(d.duration.mean(), 3),
                     round(d.duration.std(), 3), "yes" if s in used else "no (withheld)"])
    ws, r0 = B.sheet("13_Dataset_Speakers", ["Speaker ID", "Speaker", "Gender", "Recordings", "Hours", "Mean duration (s)",
                                             "SD duration (s)", "Used in experiments"], rows, [9, 24, 9, 11, 9, 13, 12, 15],
                     note="Source: dataset_audio_metrics.csv.")
    rr = r0 + 1 + len(rows)
    ws.cell(rr, 1, "Total").font = Font(name=FONT, bold=True)
    for col, nf in (("D", "#,##0"), ("E", "0.00")):
        c = ws[f"{col}{rr}"]
        c.value = f"=SUM({col}{r0 + 1}:{col}{rr - 1})"
        c.number_format = nf
        c.font = Font(name=FONT, bold=True)
        c.alignment = Alignment(horizontal="center")

    # ---------- A. Extra analyses from the paper script (if available) ----------
    pn = ROOT / "Paper_LaTeX" / "scripts" / "paper_numbers.json"
    if pn.exists():
        N = json.loads(pn.read_text(encoding="utf-8"))
        note = "From the paper analysis script (Paper_LaTeX/scripts/make_paper_assets.py); rerun it to refresh."
        if "complementarity" in N:
            B.sheet("A_Complementarity", ["Text-only vs audio-only", "Share of test (%)", "Concat acc. in group (%)",
                                          "Cross-attention acc. in group (%)"],
                    [[k, round(v["share"], 2), round(v["concat_acc"], 2), round(v["xattn_acc"], 2)] for k, v in N["complementarity"].items()],
                    [28, 14, 16, 18], note=note)
        if "complexity" in N:
            B.sheet("A_Complexity", ["Model", "Params (M)", "Size (MB)", "CPU latency (ms, batch 1)", "Throughput (/s, batch 256)"],
                    [[NAME.get(k, k), round(v["params_M"], 3), round(v["size_MB"], 2), round(v["lat_ms"], 3), round(v["throughput"])]
                     for k, v in N["complexity"].items()], [30, 11, 10, 15, 16], note=note)
        if "results" in N:
            B.sheet("A_AUC", ["Model", "Macro AUC-ROC (%)", "Macro AP (%)"],
                    [[NAME.get(k, k), round(v["auc"], 2), round(v["ap"], 2)] for k, v in N["results"].items()], [30, 14, 12], note=note)
        if "silhouette" in N:
            B.sheet("A_Silhouette", ["Representation", "Cosine silhouette"],
                    [[k, round(v, 4)] for k, v in N["silhouette"].items()], [30, 16], note=note)

    try:
        B.wb.save(OUT)
        print(f"[Results Excel] Updated: {OUT}  ({len(runs)} runs)")
    except PermissionError:
        alt = OUT.with_name(OUT.stem + f"_{datetime.datetime.now():%Y%m%d_%H%M}.xlsx")
        B.wb.save(alt)
        print(f"[Results Excel] {OUT.name} is open in Excel; saved instead as {alt.name}")


if __name__ == "__main__":
    main()
