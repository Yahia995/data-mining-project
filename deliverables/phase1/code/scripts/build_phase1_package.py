#!/usr/bin/env python
"""
scripts/build_phase1_package.py
───────────────────────────────
Build the Phase 1 deliverable assets for the Arabic Emotion Detection project:

  deliverables/phase1/raw_data/        raw CSV + provenance (sha256)
  deliverables/phase1/processed_data/  cleaned dataset + train/val/test splits
  deliverables/phase1/plots/           every figure used in the report
  deliverables/_build/stats.json       numbers quoted in the report (intermediate, not delivered)

It re-uses the project's own validation / preprocessing / split code
(src.validation.contract, src.preprocessing.*) and does NOT need network access
when data/raw/dz_emotion_raw.csv already exists.

Usage:  python scripts/build_phase1_package.py
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.preprocessing import arabic_cleaner as ac  # noqa: E402
from src.preprocessing.arabic_cleaner import process_dataframe  # noqa: E402
from src.preprocessing.split import split_dataset  # noqa: E402
from src.validation.contract import DataContract  # noqa: E402

RAW_PATH = ROOT / "data" / "raw" / "dz_emotion_raw.csv"
OUT = ROOT / "deliverables" / "phase1"
D_RAW, D_PROC, D_PLOT = (OUT / p for p in ("raw_data", "processed_data", "plots"))
D_STAT = ROOT / "deliverables" / "_build"  # intermediate numbers, not part of the package

# ── Design tokens (validated categorical palette, fixed order, one colour per emotion) ──
EMOTIONS = ["anger", "disgust", "fear", "happy", "sadness", "surprise"]
EMO_COLOR = dict(zip(EMOTIONS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]))
EMO_LABEL = {e: e.capitalize() for e in EMOTIONS}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
BLUE_SEQ = ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"]
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#a8a7a1"

plt.rcParams.update({
    "font.family": ["DejaVu Sans", "Noto Naskh Arabic"],
    "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.facecolor": SURFACE, "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
})

# Matplotlib >= 3.11 shapes / reorders Arabic natively; older versions (the pinned 3.9.2) need
# arabic-reshaper + python-bidi.  Doing both would mirror the text, so pick exactly one.
if tuple(int(x) for x in matplotlib.__version__.split(".")[:2]) >= (3, 11):
    def ar(s: str) -> str:
        return s
else:
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display
    except ImportError:
        sys.exit("pip install arabic-reshaper python-bidi   (needed to draw Arabic text with matplotlib < 3.11)")

    def ar(s: str) -> str:
        return get_display(arabic_reshaper.reshape(s))

AR_RE = re.compile(r"[؀-ۿ]")
LAT_RE = re.compile(r"[A-Za-z]")
EMOJI_RE = re.compile("[\U0001F000-\U0001FAFF☀-➿⭐❤️]")
WORD_RE = re.compile(r"[؀-ۿ]+|[A-Za-z]+")
ELONG_RE = re.compile(r"([؀-ۿA-Za-z])\1{2,}")

S: dict = {}  # every number quoted in the report ends up here


def save(fig, name: str) -> None:
    fig.savefig(D_PLOT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  figure:", name)


def pct(a, b) -> float:
    return round(100.0 * a / b, 2)


# ═════════════════════════════════════════════════════════════════════════════
# 1. Raw data, validation, preprocessing, split
# ═════════════════════════════════════════════════════════════════════════════
def load_and_process():
    if not RAW_PATH.exists():
        sys.exit(f"{RAW_PATH} missing – run `python -m src.ingestion.download` first")
    for d in (D_RAW, D_PROC, D_PLOT, D_STAT):
        d.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(RAW_PATH)
    shutil.copy2(RAW_PATH, D_RAW / RAW_PATH.name)
    sha = hashlib.sha256(RAW_PATH.read_bytes()).hexdigest()
    S["raw"] = {
        "rows": len(raw), "cols": raw.shape[1], "columns": list(raw.columns), "sha256": sha,
        "bytes": RAW_PATH.stat().st_size, "null_text": int(raw["Text"].isna().sum()),
        "unique_ids": int(raw["ID"].nunique()),
        "dup_rows": int(raw.duplicated(["Text", "Label"]).sum()),
        "label_counts": raw["Label"].value_counts().to_dict(),
        "source_counts_raw": raw["Source"].value_counts().to_dict(),
        "source_dirty": int((raw["Source"] != raw["Source"].str.strip()).sum()),
        "texts_with_conflicting_labels": int((raw.groupby("Text")["Label"].nunique() > 1).sum()),
    }
    S["raw"]["dup_pct"] = pct(S["raw"]["dup_rows"], len(raw))
    mult = raw["Text"].dropna().value_counts()
    S["raw"]["distinct_texts"] = int(len(mult))
    S["raw"]["max_repeat"] = int(mult.max())
    S["raw"]["repeat_hist"] = {int(k): int(v) for k, v in mult.value_counts().sort_index().items()}
    S["raw"]["dup_removed_by_class"] = (
        raw[raw.duplicated(["Text", "Label"])]["Label"].value_counts().to_dict()
    )

    report = DataContract(check_class_balance=True).validate(raw)
    assert not report.aborted, report.abort_reason
    rules = pd.DataFrame([r.__dict__ for r in report.results])
    S["rules"] = rules.to_dict("records")
    cleaned = report.cleaned_df

    proc = process_dataframe(cleaned)
    train, val, test = split_dataset(proc, random_state=42)
    proc.to_csv(D_PROC / "dz_emotion_processed.csv", index=False, encoding="utf-8")
    for n, d in (("train", train), ("val", val), ("test", test)):
        d.to_csv(D_PROC / f"{n}.csv", index=False, encoding="utf-8")

    # stratification fallback check (dirty Source values create 1-sample strata)
    key_counts = (proc["emotion"] + "_" + proc["source"].astype(str)).value_counts()
    S["split"] = {
        "n": {"train": len(train), "val": len(val), "test": len(test)},
        "min_stratum": int(key_counts.min()), "n_strata": int(len(key_counts)),
        "fallback_to_emotion_only": bool((key_counts < 2).any()),
        "text_overlap_train_test": len(set(train.text_raw) & set(test.text_raw)),
        "text_overlap_train_val": len(set(train.text_raw) & set(val.text_raw)),
        "text_overlap_val_test": len(set(val.text_raw) & set(test.text_raw)),
        "by_class": {n: d["emotion"].value_counts().reindex(EMOTIONS).to_dict()
                     for n, d in (("train", train), ("val", val), ("test", test))},
    }
    S["clean"] = {
        "rows": len(proc), "cols": proc.shape[1], "columns": list(proc.columns),
        "class_counts": proc["emotion"].value_counts().reindex(EMOTIONS).to_dict(),
        "unique_ids": int(proc["id"].nunique()),
        "source_counts": proc["source"].str.strip().value_counts().to_dict(),
    }
    cc = proc["emotion"].value_counts()
    S["clean"]["imbalance_ratio"] = round(cc.max() / cc.min(), 3)
    return raw, proc, train, val, test


# ═════════════════════════════════════════════════════════════════════════════
# 2. Statistics
# ═════════════════════════════════════════════════════════════════════════════
def compute_stats(raw, proc, train, val, test):
    t = proc["text_raw"]
    proc["has_ar"] = t.map(lambda s: bool(AR_RE.search(s)))
    proc["has_lat"] = t.map(lambda s: bool(LAT_RE.search(s)))
    proc["script"] = np.select(
        [proc.has_ar & ~proc.has_lat, proc.has_ar & proc.has_lat, ~proc.has_ar & proc.has_lat],
        ["Arabic script only", "Arabic + Latin mixed", "Latin only (Arabizi/French)"],
        default="No letters (emoji/digits/punct.)")
    proc["raw_chars"] = t.str.len()
    proc["raw_words"] = t.str.split().str.len()
    proc["f_emoji"] = t.map(lambda s: bool(EMOJI_RE.search(s)))
    proc["f_excl"] = t.str.contains("!", regex=False)
    proc["f_ques"] = t.str.contains(r"[?؟]", regex=True)
    proc["f_elong"] = t.map(lambda s: bool(ELONG_RE.search(s)))
    proc["f_digit"] = t.str.contains(r"\d", regex=True)

    S["script"] = {k: int(v) for k, v in proc["script"].value_counts().items()}
    S["script_by_class"] = (proc.groupby("emotion")["script"].value_counts(normalize=True)
                            .mul(100).round(2).unstack(fill_value=0).reindex(EMOTIONS).to_dict("index"))
    S["style_by_class"] = (proc.groupby("emotion")[["f_emoji", "f_excl", "f_ques", "f_elong", "f_digit"]]
                           .mean().mul(100).round(2).reindex(EMOTIONS).to_dict("index"))
    S["style_overall"] = proc[["f_emoji", "f_excl", "f_ques", "f_elong", "f_digit"]].mean().mul(100).round(2).to_dict()

    def desc(s):
        q = s.quantile([.05, .25, .5, .75, .95, .99])
        return {"mean": round(s.mean(), 2), "std": round(s.std(), 2), "min": int(s.min()), "max": int(s.max()),
                "p05": q[.05], "p25": q[.25], "median": q[.5], "p75": q[.75], "p95": q[.95], "p99": q[.99]}
    S["len_chars"], S["len_words"] = desc(proc["raw_chars"]), desc(proc["raw_words"])
    S["len_median_by_class"] = proc.groupby("emotion")[["raw_chars", "raw_words"]].median().reindex(EMOTIONS).to_dict("index")
    S["len_short"] = {"lt5_chars": int((proc.raw_chars < 5).sum()), "lt3_chars": int((proc.raw_chars < 3).sum()),
                      "one_word": int((proc.raw_words == 1).sum()), "gt500_chars": int((proc.raw_chars > 500).sum())}

    # ── Vocabulary (letters-only analysis tokens) ──
    tok_raw = [[w.lower() for w in WORD_RE.findall(s)] for s in proc["text_raw"]]
    tok_cln = [[w.lower() for w in WORD_RE.findall(s)] for s in proc["text_clean"]]

    def vstats(toks):
        c = Counter(w for d in toks for w in d)
        n = sum(c.values())
        hap = sum(1 for v in c.values() if v == 1)
        return {"types": len(c), "tokens": n, "hapax": hap, "hapax_pct_of_types": pct(hap, len(c)),
                "type_token_ratio": round(len(c) / n, 4)}
    S["vocab_raw"], S["vocab_clean"] = vstats(tok_raw), vstats(tok_cln)
    S["vocab_reduction_pct"] = round(100 * (1 - S["vocab_clean"]["types"] / S["vocab_raw"]["types"]), 2)
    S["changed_by_normalisation_pct"] = pct(int((proc.text_raw != proc.text_clean).sum()), len(proc))

    ops = {
        "Diacritics (tashkeel) removal": ac.remove_diacritics, "Tatweel (kashida) removal": ac.remove_tatweel,
        "Alef variants أ إ آ → ا": ac.normalize_alef, "Alef maksura ى → ي": ac.normalize_yeh,
        "Teh marbuta ة → ه": ac.normalize_teh_marbuta, "Repeated chars (3+ → 2)": ac.normalize_repeated_chars,
        "URL / mention / e-mail removal": ac.clean_social_noise, "Whitespace collapse": ac.clean_whitespace,
    }
    S["ops_affect_pct"] = {k: pct(int(sum(f(s) != s for s in proc.text_raw)), len(proc)) for k, f in ops.items()}

    # ── Distinctive terms per class (log-odds with informative Dirichlet prior, Monroe et al. 2008) ──
    corpus = Counter(w for d in tok_cln for w in d)
    total = sum(corpus.values())
    a0 = 500.0
    by_class = {e: Counter() for e in EMOTIONS}
    for toks, e in zip(tok_cln, proc["emotion"]):
        by_class[e].update(toks)
    rows, distinct = [], {}
    for e in EMOTIONS:
        ci = by_class[e]
        n_i = sum(ci.values())
        rest = Counter(corpus)
        rest.subtract(ci)
        n_r = total - n_i
        sc = []
        for w, cw in corpus.items():
            if cw < 10:
                continue
            a = a0 * cw / total
            yi, yr = ci.get(w, 0) + a, rest[w] + a
            delta = np.log(yi / (n_i + a0 - yi)) - np.log(yr / (n_r + a0 - yr))
            z = delta / np.sqrt(1 / yi + 1 / yr)
            sc.append((w, z, ci.get(w, 0), cw))
        sc.sort(key=lambda x: -x[1])
        distinct[e] = sc[:10]
        rows += [{"emotion": e, "rank": i + 1, "term": w, "z_score": round(z, 2), "count_in_class": c, "corpus_count": cw}
                 for i, (w, z, c, cw) in enumerate(sc[:10])]
    S["distinct_terms"] = {e: [(w, round(z, 1), c) for w, z, c, _ in v] for e, v in distinct.items()}

    # vocabulary overlap (Jaccard) between classes, types seen >= 2 times within class
    vocab = {e: {w for w, c in by_class[e].items() if c >= 2} for e in EMOTIONS}
    jac = pd.DataFrame([[len(vocab[a] & vocab[b]) / len(vocab[a] | vocab[b]) for b in EMOTIONS] for a in EMOTIONS],
                       index=EMOTIONS, columns=EMOTIONS)
    S["vocab_jaccard"] = jac.round(3).to_dict()
    S["vocab_sizes_ge2"] = {e: len(v) for e, v in vocab.items()}

    # ── Near-duplicate analysis on the exact-deduplicated data ──
    vec = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"[؀-ۿA-Za-z]+", lowercase=True)
    X = vec.fit_transform(proc["text_clean"])
    sim = (X @ X.T).toarray()
    np.fill_diagonal(sim, 0)
    iu = np.triu_indices_from(sim, k=1)
    s_pairs = sim[iu]
    lab = proc["emotion"].values
    diff = lab[iu[0]] != lab[iu[1]]
    split_of = {}
    for n, d in (("train", train), ("val", val), ("test", test)):
        for s in d["text_raw"]:
            split_of[s] = n
    sp = proc["text_raw"].map(split_of).values
    cross = sp[iu[0]] != sp[iu[1]]
    S["neardup"] = {}
    for th in (0.70, 0.85, 0.95):
        m = s_pairs > th
        S["neardup"][str(th)] = {"pairs": int(m.sum()), "pairs_diff_label": int((m & diff).sum()),
                                 "pairs_cross_split": int((m & cross).sum()),
                                 "docs_involved": int(len(set(iu[0][m]) | set(iu[1][m]))),
                                 "docs_pct": pct(len(set(iu[0][m]) | set(iu[1][m])), len(proc))}
    nn = sim.max(axis=1)
    S["neardup"]["nn_median"], S["neardup"]["nn_p90"] = float(np.median(nn).round(3)), float(np.quantile(nn, .9).round(3))
    top = np.argsort(-np.where(diff, s_pairs, 0))[:8]
    S["neardup"]["conflict_examples"] = [
        {"sim": round(float(s_pairs[k]), 3), "a": proc.text_raw[iu[0][k]], "la": lab[iu[0][k]],
         "b": proc.text_raw[iu[1][k]], "lb": lab[iu[1][k]]} for k in top]
    # re-run of the DT-33 quality-report method (1,000-record sample, TF-IDF capped at 1,500 features)
    from sklearn.metrics.pairwise import cosine_similarity
    smp = proc.sample(1000, random_state=42)
    sm_cap = cosine_similarity(TfidfVectorizer(ngram_range=(1, 2), max_features=1500).fit_transform(smp["text_clean"]))
    sm_full = cosine_similarity(TfidfVectorizer(ngram_range=(1, 2)).fit_transform(smp["text_clean"]))
    for m in (sm_cap, sm_full):
        np.fill_diagonal(m, 0)
    iu2 = np.triu_indices(1000, 1)
    S["neardup_method_check"] = {"sample_n": 1000, "pairs_gt_085_capped_1500_features": int((sm_cap[iu2] > 0.85).sum()),
                                 "pairs_gt_085_full_vocabulary": int((sm_full[iu2] > 0.85).sum())}

    # association between platform (Source) and emotion label
    from scipy.stats import chi2_contingency
    ct = pd.crosstab(proc["emotion"], proc["source"].str.strip())
    chi2, pval, dof, _ = chi2_contingency(ct)
    S["source_label_assoc"] = {"chi2": round(float(chi2), 1), "dof": int(dof), "p_value": float(pval),
                               "cramers_v": round(float(np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))), 3)}
    S["_nn"] = nn  # for the figure only (removed before saving)
    S["_pairs"] = (s_pairs, diff)
    return proc


# ═════════════════════════════════════════════════════════════════════════════
# 3. Figures
# ═════════════════════════════════════════════════════════════════════════════
def bar_gap(ax):  # 2px surface gap between fills
    for p in ax.patches:
        p.set_edgecolor(SURFACE)
        p.set_linewidth(1.2)


def box(ax, x, y, w, h, text, fc="#ffffff", ec=GREY, fs=8, bold=False, color=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color,
            fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, x1, y1, x2, y2, color=INK2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9, color=color, lw=1.1))


def fig_crispdm():
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    ax.set_xlim(0, 10); ax.set_ylim(-0.4, 4.6); ax.axis("off"); ax.grid(False)
    ph = [("1. Business\nunderstanding", "Problem, goals,\nscope, plan", "docs/methodology/\nmethodology.md"),
          ("2. Data\ncollection", "Source selection,\nraw download", "data/raw/\nsrc/ingestion/"),
          ("3. Data\nunderstanding", "Description, EDA,\nquality audit", "notebooks/\ndata_quality_report"),
          ("4. Data\npreparation", "Clean, transform,\nintegrate, enrich", "src/validation/\nsrc/preprocessing/")]
    w, gap = 2.05, 0.45
    for i, (a, b, c) in enumerate(ph):
        x = 0.1 + i * (w + gap)
        box(ax, x, 2.35, w, 1.55, a, fc="#cde2fb", ec=BLUE, fs=9.5, bold=True)
        box(ax, x, 1.2, w, 0.95, b, fs=8)
        box(ax, x, 0.15, w, 0.85, c, fc="#f3f2ee", fs=7.2, color=INK2)
        if i < 3:
            arrow(ax, x + w + 0.02, 3.12, x + w + gap - 0.02, 3.12)
    ax.text(0.1, 4.3, "Phase 1 – the four CRISP-DM steps covered by this report", fontsize=10, fontweight="bold")
    ax.text(9.9, -0.2, "middle row: what is done  ·  bottom row: where it lives in the repository", fontsize=6.8,
            ha="right", color=INK2)
    save(fig, "fig01_phase1_overview")


def fig_timeline():
    items = [
        ("Business understanding (RQ, scope, plan)", "2026-09-26", "2026-10-04", BLUE),
        ("Data collection (dataset selection, download)", "2026-09-28", "2026-10-03", BLUE),
        ("Data understanding (inspection, quality audit)", "2026-10-03", "2026-10-04", BLUE),
        ("Data preparation (contract, cleaning, split)", "2026-10-03", "2026-11-09", BLUE),
        ("Features & modeling (TF-IDF, ArSEL, 5 models)", "2026-11-09", "2026-11-16", GREY),
        ("Evaluation & API (comparison, error analysis, FastAPI)", "2026-11-16", "2026-11-23", GREY),
        ("Dashboard & delivery (Streamlit, Docker, repro. test)", "2026-11-23", "2026-11-30", GREY),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    for i, (n, a, b, c) in enumerate(items):
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        ax.barh(i, (b - a).days, left=a.toordinal(), color=c, height=0.55, edgecolor=SURFACE, linewidth=1.2)
    ax.set_yticks(range(len(items))); ax.set_yticklabels([i[0] for i in items], fontsize=8)
    ax.invert_yaxis()
    ticks = pd.date_range("2026-09-28", "2026-11-30", freq="7D")
    ax.set_xticks([d.toordinal() for d in ticks]); ax.set_xticklabels([d.strftime("%d %b") for d in ticks], fontsize=7.5)
    ax.axvline(pd.Timestamp("2026-11-08").toordinal(), color=ORANGE, lw=1.4)
    ax.text(pd.Timestamp("2026-11-08").toordinal() - 0.6, 6.45, "report date\n8 Nov", color=ORANGE, fontsize=7.5, ha="right", va="center")
    ax.grid(axis="y", visible=False)
    ax.set_title("Project plan – Phase 1 (blue) and the remaining phases (grey)")
    save(fig, "fig02_project_timeline")


def fig_funnel(raw, proc):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1, 1.25]})
    r = S["raw"]
    steps = [("Raw file", r["rows"]), ("− null text", -r["null_text"]), ("− exact\nduplicates", -r["dup_rows"]),
             ("Clean\ndataset", len(proc))]
    run, xs = 0, range(4)
    for i, (n, v) in enumerate(steps):
        if i in (0, 3):
            a1.bar(i, v, color=BLUE, width=.62); a1.text(i, v + 90, f"{v:,}", ha="center", fontsize=8)
            run = v
        else:
            a1.bar(i, -v, bottom=run + v, color=ORANGE, width=.62); a1.text(i, run + 90, f"{v:,}", ha="center", fontsize=8)
            run += v
    a1.set_xticks(list(xs)); a1.set_xticklabels([s[0] for s in steps], fontsize=7.5)
    a1.set_ylim(0, 6900); a1.set_ylabel("records"); a1.grid(axis="x", visible=False)
    a1.set_title("Record funnel"); bar_gap(a1)
    x = np.arange(6); w = 0.38
    a2.bar(x - w / 2, [S["raw"]["label_counts"][EMO_LABEL[e] if e != "happy" else "Happy"] for e in EMOTIONS], w, color=GREY, label="Raw (6,000)")
    a2.bar(x + w / 2, [S["clean"]["class_counts"][e] for e in EMOTIONS], w, color=BLUE, label="Clean (2,800)")
    for i, e in enumerate(EMOTIONS):
        a2.text(i + w / 2, S["clean"]["class_counts"][e] + 15, str(S["clean"]["class_counts"][e]), ha="center", fontsize=7)
    a2.set_xticks(x); a2.set_xticklabels([EMO_LABEL[e] for e in EMOTIONS], fontsize=7.5, rotation=20)
    a2.set_ylim(0, 1200); a2.legend(frameon=False, fontsize=7.5, loc="upper right"); a2.grid(axis="x", visible=False)
    a2.set_title("Class balance before / after"); bar_gap(a2)
    fig.tight_layout()
    save(fig, "fig03_record_funnel_and_class_balance")


def fig_repeats():
    h = S["raw"]["repeat_hist"]
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    ks = sorted(h)
    ax.bar([str(k) for k in ks], [h[k] for k in ks], color=BLUE, width=.65)
    for i, k in enumerate(ks):
        ax.text(i, h[k] + 25, f"{h[k]:,}", ha="center", fontsize=7.5)
    ax.set_xlabel("times the same (Text, Label) appears in the raw file"); ax.set_ylabel("distinct texts")
    ax.grid(axis="x", visible=False); ax.set_title("How often each text is repeated in the raw file"); bar_gap(ax)
    save(fig, "fig04_duplicate_multiplicity")


def fig_source(proc):
    ct = proc.assign(src=proc["source"].str.strip()).groupby(["emotion", "src"]).size().unstack(fill_value=0).reindex(EMOTIONS)
    pc = ct.div(ct.sum(axis=1), axis=0) * 100
    fig, ax = plt.subplots(figsize=(6.4, 2.7))
    left = np.zeros(6)
    cols = {"F": "#86b6ef", "I": "#256abf", "Y": "#0d366b"}
    for s in ["F", "I", "Y"]:
        ax.barh(range(6), pc[s], left=left, color=cols[s], label=f"Source {s}", height=.62, edgecolor=SURFACE, linewidth=1.2)
        for i, v in enumerate(pc[s]):
            ax.text(left[i] + v / 2, i, f"{v:.0f}%", ha="center", va="center", fontsize=7.5, color="#fff" if s != "F" else INK)
        left += pc[s].values
    ax.set_yticks(range(6)); ax.set_yticklabels([EMO_LABEL[e] for e in EMOTIONS]); ax.invert_yaxis()
    ax.set_xlim(0, 100); ax.set_xlabel("% of the class's clean records"); ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, ncol=3, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "fig05_source_by_emotion")
    S["source_by_class_pct"] = pc.round(1).to_dict("index")


def fig_length(proc):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    a1.hist(proc.raw_chars.clip(upper=300), bins=40, color=BLUE, edgecolor=SURFACE, linewidth=.5)
    a1.axvline(proc.raw_chars.median(), color=ORANGE, lw=1.4)
    a1.text(proc.raw_chars.median() + 4, a1.get_ylim()[1] * .92, f"median {proc.raw_chars.median():.0f}", color=ORANGE, fontsize=8)
    a1.set_xlabel("characters (clipped at 300)"); a1.set_ylabel("records"); a1.set_title("Text length")
    data = [proc.loc[proc.emotion == e, "raw_words"].clip(upper=60) for e in EMOTIONS]
    bp = a2.boxplot(data, vert=False, patch_artist=True, widths=.55, showfliers=False,
                    medianprops=dict(color=INK, lw=1.4), whiskerprops=dict(color=GREY), capprops=dict(color=GREY))
    for p, e in zip(bp["boxes"], EMOTIONS):
        p.set_facecolor(EMO_COLOR[e]); p.set_edgecolor(SURFACE)
    a2.set_yticks(range(1, 7)); a2.set_yticklabels([EMO_LABEL[e] for e in EMOTIONS]); a2.invert_yaxis()
    a2.set_xlabel("words per text"); a2.set_title("Word count by emotion"); a2.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "fig06_length_distribution")


def fig_script(proc):
    order = ["Arabic script only", "Arabic + Latin mixed", "Latin only (Arabizi/French)", "No letters (emoji/digits/punct.)"]
    cols = ["#0d366b", "#3987e5", "#eb6834", GREY]
    pc = pd.DataFrame(S["script_by_class"]).T.reindex(EMOTIONS)[order]
    fig, ax = plt.subplots(figsize=(6.6, 2.8))
    left = np.zeros(6)
    for o, c in zip(order, cols):
        ax.barh(range(6), pc[o], left=left, color=c, label=o, height=.62, edgecolor=SURFACE, linewidth=1.2)
        left += pc[o].values
    ax.set_yticks(range(6)); ax.set_yticklabels([EMO_LABEL[e] for e in EMOTIONS]); ax.invert_yaxis()
    ax.set_xlim(0, 100); ax.set_xlabel("% of records"); ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="lower center", bbox_to_anchor=(0.45, 1.0))
    save(fig, "fig13_script_composition")


def fig_style():
    keys = [("f_excl", "contains “!”"), ("f_ques", "contains “?” / “؟”"), ("f_emoji", "contains an emoji"),
            ("f_elong", "letter elongation (3+ same)")]
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.7), sharey=True)
    for ax, (k, t) in zip(axes, keys):
        vals = [S["style_by_class"][e][k] for e in EMOTIONS]
        ax.barh(range(6), vals, color=[EMO_COLOR[e] for e in EMOTIONS], height=.62, edgecolor=SURFACE, linewidth=1.2)
        for i, v in enumerate(vals):
            ax.text(v + max(vals) * .03, i, f"{v:.0f}%", va="center", fontsize=7)
        ax.set_xlim(0, max(vals) * 1.3); ax.set_title(t, fontsize=8, loc="left"); ax.grid(axis="y", visible=False)
        ax.tick_params(labelsize=7)
    axes[0].set_yticks(range(6)); axes[0].set_yticklabels([EMO_LABEL[e] for e in EMOTIONS]); axes[0].invert_yaxis()
    fig.tight_layout()
    save(fig, "fig07_stylistic_markers")


def fig_terms():
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 5.0))
    for ax, e in zip(axes.ravel(), EMOTIONS):
        terms = S["distinct_terms"][e][:8]
        zs = [z for _, z, _ in terms]
        ax.barh(range(len(terms)), zs, color=EMO_COLOR[e], height=.65, edgecolor=SURFACE, linewidth=1.2)
        ax.set_yticks(range(len(terms)))
        ax.set_yticklabels([ar(w) if AR_RE.search(w) else w for w, _, _ in terms], fontsize=10)
        ax.invert_yaxis(); ax.set_title(EMO_LABEL[e], fontsize=9); ax.grid(axis="y", visible=False)
        ax.tick_params(axis="x", labelsize=7)
        for i, (w, z, c) in enumerate(terms):
            ax.text(z + .1, i, f"n={c}", va="center", fontsize=6.5, color=INK2)
        ax.set_xlim(0, max(zs) * 1.3)
    fig.supxlabel("log-odds z-score vs. the other five emotions (higher = more characteristic)", fontsize=8, color=INK2)
    fig.tight_layout()
    save(fig, "fig08_distinctive_terms_per_emotion")


def fig_overlap():
    jac = pd.DataFrame(S["vocab_jaccard"]).reindex(index=EMOTIONS, columns=EMOTIONS)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", BLUE_SEQ)
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    off = jac.values.copy(); np.fill_diagonal(off, np.nan)
    im = ax.imshow(off, cmap=cmap, vmin=np.nanmin(off) * .9, vmax=np.nanmax(off) * 1.05)
    for i in range(6):
        for j in range(6):
            if i == j:
                ax.text(j, i, "–", ha="center", va="center", color=INK2)
            else:
                v = jac.values[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                        color="#fff" if v > (np.nanmin(off) + np.nanmax(off)) / 2 else INK)
    ax.set_xticks(range(6)); ax.set_xticklabels([EMO_LABEL[e] for e in EMOTIONS], rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(6)); ax.set_yticklabels([EMO_LABEL[e] for e in EMOTIONS], fontsize=8)
    ax.grid(False); ax.set_title("Vocabulary overlap (Jaccard)")
    fig.colorbar(im, ax=ax, fraction=.046, pad=.04).outline.set_visible(False)
    save(fig, "fig14_vocabulary_overlap")


def fig_neardup():
    s_pairs, diff = S["_pairs"]
    ths = ["0.7", "0.85", "0.95"]
    same = [S["neardup"][t]["pairs"] - S["neardup"][t]["pairs_diff_label"] for t in ths]
    dif = [S["neardup"][t]["pairs_diff_label"] for t in ths]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.8))
    a1.hist(S["_nn"], bins=40, color=BLUE, edgecolor=SURFACE, linewidth=.5)
    a1.set_xlabel("cosine similarity to the nearest other record"); a1.set_ylabel("records")
    a1.set_title("Nearest-neighbour similarity")
    x = np.arange(3)
    a2.bar(x, same, .55, color=BLUE, label="same label", edgecolor=SURFACE, linewidth=1.2)
    a2.bar(x, dif, .55, bottom=same, color=ORANGE, label="different label", edgecolor=SURFACE, linewidth=1.2)
    top = max(s_ + d_ for s_, d_ in zip(same, dif))
    a2.set_ylim(0, top * 1.35)
    for i in range(3):
        a2.text(i, same[i] + dif[i] + top * 0.04, f"{same[i] + dif[i]}  ({dif[i]} conflicting)", ha="center", fontsize=7.5)
    a2.set_xticks(x); a2.set_xticklabels([f"> {t}" for t in ths]); a2.set_xlabel("similarity threshold")
    a2.set_ylabel("record pairs"); a2.legend(frameon=False, fontsize=7.5, loc="upper right"); a2.grid(axis="x", visible=False)
    a2.set_title("Near-duplicate pairs")
    fig.tight_layout()
    save(fig, "fig09_near_duplicates")


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(7.4, 3.5))
    ax.set_xlim(0, 11.4); ax.set_ylim(0, 5.0); ax.axis("off"); ax.grid(False)
    steps = [("1  Data contract", "14 rules (VR-001 … 042)", "drops 1 null text\ndrops 3,199 duplicates\nflags 2 short, 28 no-Arabic"),
             ("2  Normalise text", "Arabic orthography", "diacritics, tatweel, alef,\nyeh, teh marbuta,\nrepeats, URLs, mentions"),
             ("3  Tokenise + derive", "new attributes", "text_clean, text_tokens,\ntext_length, word_count,\nemotion_id (0–5)"),
             ("4  Stratified split", "70 / 15 / 15, seed 42", "by emotion (and source\nwhen every stratum\nhas ≥ 2 records)")]
    w, gap = 2.3, 0.65
    for i, (t, sub, note) in enumerate(steps):
        x = 0.1 + i * (w + gap)
        box(ax, x, 2.75, w, 1.25, f"{t}\n{sub}", fc="#cde2fb", ec=BLUE, fs=8)
        ax.text(x + w / 2, 2.55, note, ha="center", va="top", fontsize=7, color=INK2, linespacing=1.35)
        if i < 3:
            arrow(ax, x + w + .02, 3.37, x + w + gap - .02, 3.37)
    ax.text(0.1, 4.3, "INPUT  data/raw/dz_emotion_raw.csv  (6,000 × 5)", fontsize=7.5, color=INK2)
    ax.text(11.3, 4.3, "OUTPUT  processed CSV + train / val / test", fontsize=7.5, color=INK2, ha="right")
    box(ax, 0.1, 0.2, 11.0, 0.7, "Quality control around the pipeline:   pytest (43 tests)   ·   GitHub Actions CI   ·   data_quality_report.md   ·   fixed random seed",
        fc="#f3f2ee", fs=7.4, color=INK2)
    ax.text(0.1, 4.95, "Data preparation pipeline (run_pipeline.py)", fontsize=10, fontweight="bold", va="top")
    save(fig, "fig10_preparation_pipeline")


def fig_vocab():
    v1, v2 = S["vocab_raw"], S["vocab_clean"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 2.6))
    a1.bar(["Raw text", "Normalised"], [v1["types"], v2["types"]], color=[GREY, BLUE], width=.55, edgecolor=SURFACE, linewidth=1.2)
    for i, v in enumerate([v1["types"], v2["types"]]):
        a1.text(i, v + 120, f"{v:,}", ha="center", fontsize=8)
    a1.set_title("Distinct word forms"); a1.grid(axis="x", visible=False); a1.set_ylim(0, v1["types"] * 1.15)
    a2.bar(["Raw text", "Normalised"], [v1["hapax_pct_of_types"], v2["hapax_pct_of_types"]], color=[GREY, BLUE], width=.55,
           edgecolor=SURFACE, linewidth=1.2)
    for i, v in enumerate([v1["hapax_pct_of_types"], v2["hapax_pct_of_types"]]):
        a2.text(i, v + 1.2, f"{v:.1f}%", ha="center", fontsize=8)
    a2.set_title("Word forms seen only once"); a2.set_ylim(0, 100); a2.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "fig11_vocabulary_before_after")


def fig_split():
    fig, ax = plt.subplots(figsize=(6.4, 2.7))
    left = np.zeros(3)
    names = ["train", "val", "test"]
    for e in EMOTIONS:
        vals = np.array([S["split"]["by_class"][n][e] for n in names])
        ax.barh(range(3), vals, left=left, color=EMO_COLOR[e], label=EMO_LABEL[e], height=.6, edgecolor=SURFACE, linewidth=1.4)
        for i, v in enumerate(vals):
            if v > 40:
                ax.text(left[i] + v / 2, i, str(v), ha="center", va="center", fontsize=7, color="#fff" if e in ("anger", "sadness", "surprise", "disgust") else INK)
        left += vals
    for i, n in enumerate(names):
        ax.text(left[i] + 25, i, f"{S['split']['n'][n]:,}", va="center", fontsize=8, fontweight="bold")
    ax.set_yticks(range(3)); ax.set_yticklabels(names); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 2200); ax.set_xlabel("records")
    ax.legend(frameon=False, fontsize=7, ncol=6, loc="lower center", bbox_to_anchor=(0.5, 1.0), columnspacing=1.0, handlelength=1.2)
    save(fig, "fig12_split_distribution")


def main():
    print("1/3 loading, validating, preprocessing, splitting …")
    raw, proc, train, val, test = load_and_process()
    print("2/3 computing statistics …")
    proc = compute_stats(raw, proc, train, val, test)
    print("3/3 drawing figures …")
    fig_crispdm(); fig_timeline(); fig_funnel(raw, proc); fig_repeats(); fig_source(proc); fig_length(proc)
    fig_script(proc); fig_style(); fig_terms(); fig_overlap(); fig_neardup(); fig_pipeline(); fig_vocab(); fig_split()
    S.pop("_nn"); S.pop("_pairs")
    (D_STAT / "stats.json").write_text(json.dumps(S, ensure_ascii=False, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                                       encoding="utf-8")
    print("done →", OUT)


if __name__ == "__main__":
    main()
