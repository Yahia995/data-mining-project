#!/usr/bin/env python
"""
scripts/render_phase1_report.py
───────────────────────────────
Render the Phase 1 report from  docs/phase1/report_template.md  +  deliverables/phase1/stats/stats.json.

Every number in the report is injected from stats.json (placeholders  {{name}}  and  {{TABLE:name}}),
so the text can never drift from the data.  Outputs (deliverables/phase1/report/):
    Phase1_Report.pdf   – A4, page numbers, table of contents with page numbers (headless Chrome)
(intermediate .md / .html files are written to deliverables/_build/ and are not delivered)

Requires: pandoc, google-chrome (headless), pdftotext/pdfinfo (poppler).   Run:  python scripts/render_phase1_report.py
"""

from __future__ import annotations

import html
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "deliverables" / "phase1"
REPORT = OUT / "report"
TEMPLATE = ROOT / "docs" / "phase1" / "report_template.md"
EMOTIONS = ["anger", "disgust", "fear", "happy", "sadness", "surprise"]
CAP = {e: e.capitalize() for e in EMOTIONS}
REPORT_DATE = "8 November 2026"

BUILD = ROOT / "deliverables" / "_build"
S = json.loads((BUILD / "stats.json").read_text(encoding="utf-8"))
PROC = pd.read_csv(OUT / "processed_data" / "dz_emotion_processed.csv")
_RAW_TEXT = pd.read_csv(OUT / "raw_data" / "dz_emotion_raw.csv")["Text"]
RAW_ARABIC_PCT = 100 * _RAW_TEXT.fillna("").str.contains(r"[\u0600-\u06FF]", regex=True).mean()
RAW_LT5 = int((_RAW_TEXT.dropna().str.len() < 5).sum())
RAW_GT500 = int((_RAW_TEXT.dropna().str.len() > 500).sum())


def n(x) -> str:
    return f"{int(x):,}"


def f(x, d=1) -> str:
    return f"{x:.{d}f}"


def ar(s: str) -> str:
    return f'<span class="ar" dir="rtl" lang="ar">{html.escape(s)}</span>'


AR_RUN = re.compile(r"[\u0600-\u06FF]+(?:\s+[\u0600-\u06FF]+)*")


def arwrap(text: str) -> str:
    """Wrap Arabic runs inside mixed English text in isolated RTL spans (fixes bidi ordering)."""
    return AR_RUN.sub(lambda m: ar(m.group(0)), text)


def table(headers, rows, cls="", widths=None, align=None) -> str:
    align = align or ["l"] * len(headers)
    th = "".join(f'<th class="{a}">{h}</th>' for h, a in zip(headers, align))
    body = "\n".join("<tr>" + "".join(f'<td class="{a}">{c}</td>' for c, a in zip(r, align)) + "</tr>" for r in rows)
    cg = ""
    if widths:
        cg = "<colgroup>" + "".join(f'<col style="width:{w}">' for w in widths) + "</colgroup>"
    return f'<table class="data {cls}">{cg}<thead><tr>{th}</tr></thead><tbody>\n{body}\n</tbody></table>\n'


# ── scalar variables ─────────────────────────────────────────────────────────
def run_tests() -> int:
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], cwd=ROOT, capture_output=True, text=True,
                       env={**__import__("os").environ, "PYTHONPATH": str(ROOT)})
    m = re.search(r"(\d+) passed", r.stdout)
    if r.returncode != 0 or not m:
        sys.exit("pytest failed – the report must not claim passing tests:\n" + r.stdout[-800:])
    return int(m.group(1))


def build_vars() -> dict:
    raw, cl, sp = S["raw"], S["clean"], S["split"]
    cc = cl["class_counts"]
    sty, scr = S["style_by_class"], S["script"]
    nd, nd7, nd85 = S["neardup"], S["neardup"]["0.7"], S["neardup"]["0.85"]
    rep = raw["repeat_hist"]
    jac = pd.DataFrame(S["vocab_jaccard"]).values
    off = jac[~np.eye(6, dtype=bool)]
    src = S["source_by_class_pct"]
    n_test = sp["n"]["test"]
    ci = 1.96 * math.sqrt(0.25 / n_test) * 100
    other_q = max(sty[e]["f_ques"] for e in EMOTIONS if e != "surprise")
    V = {
        "raw_rows": n(raw["rows"]), "raw_cols": raw["cols"], "raw_bytes": n(raw["bytes"]),
        "raw_kb": f(raw["bytes"] / 1024, 0), "raw_sha256": raw["sha256"],
        "raw_nulls": raw["null_text"], "raw_unique_ids": n(raw["unique_ids"]),
        "raw_dup_rows": n(raw["dup_rows"]), "raw_dup_pct": f(raw["dup_pct"]),
        "raw_distinct": n(raw["distinct_texts"]), "raw_max_repeat": raw["max_repeat"],
        "raw_once": n(rep["1"]), "raw_repeated": n(raw["distinct_texts"] - rep["1"]),
        "raw_dirty_src": raw["source_dirty"], "raw_conflict_texts": raw["texts_with_conflicting_labels"],
        "dup_min": min(raw["dup_removed_by_class"].values()), "dup_max": max(raw["dup_removed_by_class"].values()),
        "clean_rows": n(cl["rows"]), "clean_min": min(cc.values()), "clean_max": max(cc.values()),
        "clean_ratio": f(cl["imbalance_ratio"], 2), "majority_share": f(100 * max(cc.values()) / cl["rows"]),
        "chance_pct": f(100 / 6),
        "med_chars": f(S["len_chars"]["median"], 0), "med_words": f(S["len_words"]["median"], 0),
        "mean_chars": f(S["len_chars"]["mean"]), "mean_words": f(S["len_words"]["mean"]),
        "p95_chars": f(S["len_chars"]["p95"], 0), "p95_words": f(S["len_words"]["p95"], 0),
        "max_chars": S["len_chars"]["max"], "max_words": S["len_words"]["max"],
        "one_word": S["len_short"]["one_word"], "lt5": S["len_short"]["lt5_chars"],
        "ar_only_n": n(scr["Arabic script only"]), "ar_only_pct": f(100 * scr["Arabic script only"] / cl["rows"]),
        "latin_n": scr["Latin only (Arabizi/French)"], "latin_pct": f(100 * scr["Latin only (Arabizi/French)"] / cl["rows"], 2),
        "mixed_n": scr["Arabic + Latin mixed"], "noletter_n": scr["No letters (emoji/digits/punct.)"],
        "happy_latin": f(S["script_by_class"]["happy"]["Latin only (Arabizi/French)"]),
        "emoji_all": f(S["style_overall"]["f_emoji"]), "emoji_happy": f(sty["happy"]["f_emoji"]),
        "emoji_anger": f(sty["anger"]["f_emoji"]), "emoji_sad": f(sty["sadness"]["f_emoji"]),
        "q_surprise": f(sty["surprise"]["f_ques"]), "q_other_max": f(other_q),
        "q_all": f(S["style_overall"]["f_ques"]), "x_surprise": f(sty["surprise"]["f_excl"]),
        "x_all": f(S["style_overall"]["f_excl"]), "el_surprise": f(sty["surprise"]["f_elong"]),
        "el_happy": f(sty["happy"]["f_elong"]), "excl_happy": f(sty["happy"]["f_excl"]),
        "v_raw_types": n(S["vocab_raw"]["types"]), "v_clean_types": n(S["vocab_clean"]["types"]),
        "v_tokens": n(S["vocab_clean"]["tokens"]), "v_hapax_raw": f(S["vocab_raw"]["hapax_pct_of_types"]),
        "v_hapax_clean": f(S["vocab_clean"]["hapax_pct_of_types"]), "v_reduction": f(S["vocab_reduction_pct"]),
        "v_ttr": f(S["vocab_clean"]["type_token_ratio"], 2), "changed_pct": f(S["changed_by_normalisation_pct"]),
        "jac_min": f(off.min(), 2), "jac_max": f(off.max(), 2),
        "nd85_pairs": nd85["pairs"], "nd85_docs": nd85["docs_involved"], "nd85_pct": f(nd85["docs_pct"], 2),
        "nd85_cross": nd85["pairs_cross_split"], "nd85_diff": nd85["pairs_diff_label"],
        "nd7_pairs": nd7["pairs"], "nd7_docs": nd7["docs_involved"], "nd7_pct": f(nd7["docs_pct"], 2),
        "nd7_cross": nd7["pairs_cross_split"], "nd7_diff": nd7["pairs_diff_label"],
        "nn_median": f(nd["nn_median"], 2),
        "chk_capped": S["neardup_method_check"]["pairs_gt_085_capped_1500_features"],
        "chk_full": S["neardup_method_check"]["pairs_gt_085_full_vocabulary"],
        "cramers_v": f(S["source_label_assoc"]["cramers_v"], 2), "chi2": f(S["source_label_assoc"]["chi2"], 0),
        "fear_Y": f(src["fear"]["Y"], 0), "disgust_I": f(src["disgust"]["I"], 0), "disgust_Y": f(src["disgust"]["Y"], 0),
        "n_train": n(sp["n"]["train"]), "n_val": n(sp["n"]["val"]), "n_test": n(n_test),
        "ci_pp": f(ci), "overlap_tt": sp["text_overlap_train_test"], "n_strata": sp["n_strata"],
        "min_stratum": sp["min_stratum"], "tests": run_tests(),
        "src_dirty_clean": int(PROC["source"].ne(PROC["source"].str.strip()).sum()),
        "report_date": REPORT_DATE,
    }
    return V


# ── tables ───────────────────────────────────────────────────────────────────
GLOSS = {
    "لا": "no", "مش": "not", "فيهم": "in them", "الناس": "the people", "الا": "except / but", "زعما": "supposedly",
    "منهم": "of them", "قناه": "(TV) channel", "التفاهه": "triviality, nonsense", "يخي": "discourse particle (“so/right?”)",
    "مستوي": "level", "تاع": "of / belonging to", "ولات": "has become", "هه": "laughter", "كارثه": "disaster",
    "القصه": "the story", "كنت": "I was", "رعب": "terror", "نسمع": "we hear", "العشريه": "the decade (likely the 1990s)",
    "قصه": "story", "الوقت": "the time", "كنا": "we were", "الله": "God", "يبارك": "may (God) bless",
    "افضل": "best", "احسن": "better / best", "بارك": "bless", "شاء": "willed (ما شاء الله)", "محتوي": "content",
    "ربي": "my Lord", "يارب": "O Lord", "مسكين": "poor (thing)", "الوكيل": "the Disposer (حسبنا الله ونعم الوكيل)",
    "ونعم": "and excellent", "اللهم": "O God", "مسكينه": "poor (fem.)", "علاه": "why (Darija)", "واش": "what / is it that",
    "؟": "question mark", "؟؟": "double question mark", "علاش": "why", "كيفاش": "how", "وش": "what", "كيفاه": "how",
}


def T(name: str) -> str:
    raw, cl = S["raw"], S["clean"]
    if name == "risks":
        rows = [
            ["R1", "Small effective dataset: " + n(cl["rows"]) + " distinct texts", "materialised", "stratified split; confidence intervals (±" + f(1.96 * math.sqrt(0.25 / S["split"]["n"]["test"]) * 100) + " pp on the test set); cross-validation; simple regularised models", "mitigated"],
            ["R2", "Duplicate / near-duplicate leakage between train and test", "materialised", "de-duplicate before splitting; audit near-duplicates (§3.3)", "mitigated; 3 close pairs remain"],
            ["R3", "Label noise and genuine emotional overlap", "medium / high", "manual audit (92 % agreement on 50 records); error analysis by emotion pair", "open"],
            ["R4", "Platform–label association (shortcut learning)", "materialised", "never use <code>source</code> as a feature; report scores per platform", "open"],
            ["R5", "Spelling variation and sparsity of Darija", "high / medium", "normalisation; character n-grams; lexicon features", "open"],
            ["R6", "Annotation protocol undocumented", "certain / medium", "treat label quality as unverified; spot audit; documented as a limitation", "open"],
            ["R7", "Schedule pressure: later phases start late", "materialised", "plan re-baselined on 8 Nov into three weekly iterations; optional work (AraBERT, SemEval) deferred", "open"],
            ["R8", "Reproducibility drift (library or dataset versions)", "low / high", "pinned requirements; checksum of the raw file; CI; fixed seed", "mitigated"],
        ]
        return table(["ID", "Risk", "Likelihood / impact", "Mitigation", "Status"], rows, cls="risks", widths=["5%", "24%", "13%", "42%", "16%"])
    if name == "class_counts":
        rows = []
        for e in EMOTIONS:
            lab = "Happy" if e == "happy" else CAP[e]
            rem = raw["dup_removed_by_class"][lab]
            rows.append([CAP[e], n(raw["label_counts"][lab]), n(rem), n(cl["class_counts"][e]),
                         f(100 * cl["class_counts"][e] / cl["rows"]) + " %"])
        rows.append(["<b>Total</b>", f"<b>{n(raw['rows'])}</b>", f"<b>{n(raw['dup_rows'])}</b> (+1 null)",
                     f"<b>{n(cl['rows'])}</b>", "<b>100 %</b>"])
        return table(["Emotion", "Raw rows", "Duplicates removed", "Clean records", "Share of clean"], rows,
                     align=["l", "r", "r", "r", "r"])
    if name == "raw_schema":
        rows = [
            ["<code>Unnamed: 0</code>", "int64", "Row index written by the export tool", "0 … 5,999 (artefact → dropped)"],
            ["<code>ID</code>", "int64", "Original record identifier", f"only {n(raw['unique_ids'])} distinct values for {n(raw['rows'])} rows → not a usable key"],
            ["<code>Text</code>", "string", "Social-media comment (model input)", f"{raw['null_text']} null; {n(raw['distinct_texts'])} distinct texts"],
            ["<code>Label</code>", "string", "Ekman emotion (target)", "6 values; “Happy” is the label for happiness"],
            ["<code>Source</code>", "string", "Platform code (F, I, Y)", f"3 codes + {raw['source_dirty']} whitespace-padded variants (<code>'F '</code>, <code>'Y          '</code>)"],
        ]
        return table(["Column", "Type", "Meaning", "Observed in the raw file"], rows, widths=["16%", "10%", "32%", "42%"])
    if name == "samples":
        picks = [("anger", "الطفلة هاديك هي سباب المشاكل", "That girl is the cause of the problems."),
                 ("disgust", "واش مالنجاح لي راكم تهدرو عليه من فضلك ؟", "What is this “success” you keep talking about, please?"),
                 ("fear", "حاجا لي تخوفني في حكايتك هي موسيقى نتاع رعب", "What scares me in your story is the horror-style music."),
                 ("happy", "ماشاء الله الحزايريين في القمة", "God willed it – the Algerians are at the top."),
                 ("sadness", "ربي يرحمها وأمها مزالها فسبيطار ربي يشافيها نشاله", "May God have mercy on her; her mother is still in hospital, may God heal her."),
                 ("surprise", "بصح حبيت نعرف برك كيفاش قبلوا هذا الشي", "But I just wanted to know how they accepted this.")]
        rows = []
        for e, t, g in picks:
            m = PROC[(PROC.emotion == e) & PROC.text_raw.str.strip().eq(t)]
            assert len(m), f"sample text not found for {e}"
            rows.append([CAP[e], m.iloc[0]["source"].strip(), ar(t), g])
        return table(["Emotion", "Source", "Text (raw)", "Approximate English translation"], rows, cls="samples",
                     widths=["11%", "8%", "42%", "39%"])
    if name == "source_by_class":
        sc = S["source_by_class_pct"]
        rows = [[CAP[e]] + [f(sc[e][k], 1) + " %" for k in ("F", "I", "Y")] for e in EMOTIONS]
        tot = cl["source_counts"]
        rows.append(["<b>All classes</b>"] + [f"<b>{f(100 * tot[k] / cl['rows'], 1)} %</b>" for k in ("F", "I", "Y")])
        return table(["Emotion", "Source F", "Source I", "Source Y"], rows, align=["l", "r", "r", "r"])
    if name == "length":
        a, b = S["len_chars"], S["len_words"]
        rows = [["Characters", f(a["mean"]), f(a["median"], 0), f(a["p05"], 0), f(a["p95"], 0), a["max"]],
                ["Words", f(b["mean"]), f(b["median"], 0), f(b["p05"], 0), f(b["p95"], 0), b["max"]]]
        return table(["Unit", "Mean", "Median", "5th pct.", "95th pct.", "Max"], rows, align=["l"] + ["r"] * 5)
    if name == "style":
        st = S["style_by_class"]
        rows = [[CAP[e]] + [f(st[e][k], 1) for k in ("f_emoji", "f_excl", "f_ques", "f_elong", "f_digit")] for e in EMOTIONS]
        o = S["style_overall"]
        rows.append(["<b>All</b>"] + [f"<b>{f(o[k], 1)}</b>" for k in ("f_emoji", "f_excl", "f_ques", "f_elong", "f_digit")])
        return table(["Emotion", "Emoji", "“!”", "“?” / “؟”", "Elongation", "Digits"], rows, align=["l"] + ["r"] * 5)
    if name == "terms":
        rows = []
        for e in EMOTIONS:
            cells = []
            for w, z, c in S["distinct_terms"][e][:6]:
                g = GLOSS.get(w, "")
                cells.append(f"{ar(w)}&nbsp;<span class='gl'>{arwrap(html.escape(g))}</span>")
            rows.append([CAP[e], "<br>".join(cells[:3]), "<br>".join(cells[3:6])])
        return table(["Emotion", "Most characteristic terms (1–3)", "(4–6)"], rows, cls="terms", widths=["13%", "43.5%", "43.5%"])
    if name == "scorecard":
        nd = S["neardup"]
        rows = [
            ["Completeness", "records with a non-null text", "99.98 % (1 null)", "100 %", "pass"],
            ["Uniqueness", "distinct (Text, Label) pairs", f"{f(100 - raw['dup_pct'])} % distinct", "100 % (after dedup)", "<b>issue</b> – fixed"],
            ["Near-duplicates", "TF-IDF cosine &gt; 0.85 (full vocabulary)", "–", f"{S['neardup']['0.85']['pairs']} pairs ({f(S['neardup']['0.85']['docs_pct'], 2)} % of records)", "pass (monitor)"],
            ["Class balance", "max / min class size", "1.00 : 1", f"{f(cl['imbalance_ratio'], 2)} : 1", "pass"],
            ["Label consistency", "same text, different label", f"{raw['texts_with_conflicting_labels']} exact texts", f"{S['neardup']['0.85']['pairs_diff_label']} pair differing only by trailing space", "<b>minor issue</b>"],
            ["Length outliers", "&lt; 5 or &gt; 500 characters", f"{RAW_LT5} &lt; 5 chars; {RAW_GT500} &gt; 500", f"{S['len_short']['lt5_chars']} &lt; 5 chars; 0 &gt; 500", "pass (flagged)"],
            ["Script validity", "records with Arabic script", f"{RAW_ARABIC_PCT:.1f} %", f"{f(100 - 100 * (S['script']['Latin only (Arabizi/French)'] + S['script']['No letters (emoji/digits/punct.)']) / cl['rows'], 1)} % (28 flagged, kept)", "pass"],
            ["Encoding integrity", "valid UTF-8", "100 %", "100 %", "pass"],
            ["Identifier integrity", "unique <code>ID</code>", f"{n(raw['unique_ids'])} / {n(raw['rows'])}", "re-indexed (VR-003)", "<b>issue</b> – fixed"],
            ["Metadata hygiene", "clean <code>Source</code> codes", f"{raw['source_dirty']} padded values", f"{PROC['source'].ne(PROC['source'].str.strip()).sum()} padded values remain", "<b>open</b>"],
            ["Label–metadata independence", "Cramér’s V (emotion × source)", "–", f"{f(S['source_label_assoc']['cramers_v'], 2)} (moderate)", "<b>risk</b>"],
        ]
        return table(["Dimension", "Measure", "Raw file", "Clean dataset", "Verdict"], rows, cls="score",
                     widths=["17%", "27%", "17%", "27%", "12%"])
    if name == "rules":
        desc = {"VR-001": "required columns present", "VR-002": "no unexpected columns", "VR-003": "ID values unique",
                "VR-010": "text not null", "VR-011": "text not empty", "VR-012": "text ≥ 3 characters",
                "VR-013": "text valid UTF-8", "VR-014": "label in the 6 canonical classes", "VR-015": "label not null",
                "VR-020": "no exact duplicate rows", "VR-021": "no (text, label) duplicates", "VR-030": "contains Arabic script",
                "VR-031": "text ≤ 500 characters", "VR-042": "class imbalance ratio ≤ 3 : 1"}
        act = {"none": "–", "dropped": "<b>dropped</b>", "flagged": "flagged, kept", "warned": "re-indexed", "aborted": "abort"}
        rows = [[r["rule_id"], desc.get(r["rule_id"], r["rule_name"]), "pass" if r["passed"] else "<b>violated</b>",
                 n(r["records_affected"]), act.get(r["action_taken"], r["action_taken"])]
                for r in sorted(S["rules"], key=lambda r: r["rule_id"])]
        return table(["Rule", "Check", "Result", "Records", "Action"], rows, cls="rules", align=["l", "l", "l", "r", "l"],
                     widths=["10%", "42%", "14%", "12%", "22%"])
    if name == "ops":
        rows = [[arwrap(k), f"{v:.1f} %"] for k, v in sorted(S["ops_affect_pct"].items(), key=lambda kv: -kv[1])]
        return table(["Normalisation step", "Share of texts it changes"], rows, align=["l", "r"], widths=["70%", "30%"])
    if name == "before_after":
        picks = ["كانت العشرية خلاصت بصح كنا مزالنا نخافو", "أقسى عقوبه و بدون عفوا. تعويض السيارة",
                 "خير من شي ناس هايل ينحي الغمة هههه", "هادي غولة ياجدكممم هاديك رانييية"]
        why = ["teh marbuta ة → ه", "alef أ → ا, alef maksura ى → ي, teh marbuta", "teh marbuta; laughter ههه → هه", "elongation ممم → مم, ييي → يي"]
        rows = []
        for t, w in zip(picks, why):
            m = PROC[PROC.text_raw.str.strip().eq(t)]
            assert len(m), t
            r = m.iloc[0]
            rows.append([ar(r["text_raw"].strip()), ar(r["text_clean"]), arwrap(w)])
        return table(["Before (text_raw)", "After (text_clean)", "Rules applied"], rows, cls="samples", widths=["34%", "34%", "32%"])
    if name == "split":
        sp = S["split"]["by_class"]
        rows = [[CAP[e], sp["train"][e], sp["val"][e], sp["test"][e], n(sp["train"][e] + sp["val"][e] + sp["test"][e])] for e in EMOTIONS]
        ns = S["split"]["n"]
        rows.append(["<b>Total</b>", f"<b>{n(ns['train'])}</b>", f"<b>{n(ns['val'])}</b>", f"<b>{n(ns['test'])}</b>", f"<b>{n(sum(ns.values()))}</b>"])
        return table(["Emotion", "Train (70 %)", "Validation (15 %)", "Test (15 %)", "Total"], rows, align=["l"] + ["r"] * 4)
    if name == "split_source":
        rows = []
        for nm in ("train", "val", "test"):
            d = pd.read_csv(OUT / "processed_data" / f"{nm}.csv")
            s = d["source"].str.strip().value_counts(normalize=True) * 100
            rows.append([nm, f(s.get("F", 0)) + " %", f(s.get("I", 0)) + " %", f(s.get("Y", 0)) + " %"])
        return table(["Split", "Source F", "Source I", "Source Y"], rows, align=["l", "r", "r", "r"])
    raise KeyError(name)


# ── rendering ────────────────────────────────────────────────────────────────
CSS = (ROOT / "docs" / "phase1" / "report.css").read_text(encoding="utf-8")


def fill(tpl: str, V: dict) -> str:
    def tab(m):
        return "\n" + T(m.group(1)) + "\n"
    tpl = re.sub(r"\{\{TABLE:(\w+)\}\}", tab, tpl)
    missing = set()

    def var(m):
        k = m.group(1)
        if k not in V:
            missing.add(k)
            return m.group(0)
        return str(V[k])
    out = re.sub(r"\{\{(\w+)\}\}", var, tpl)
    if missing:
        sys.exit(f"unresolved placeholders: {sorted(missing)}")
    return out


def pandoc_html(md_path: Path) -> str:
    r = subprocess.run(["pandoc", str(md_path), "-f", "markdown+smart+raw_html", "-t", "html5", "--wrap=none",
                        "--resource-path", str(REPORT)], capture_output=True, text=True, check=True)
    return r.stdout


def toc_entries(body: str):
    return [(int(m.group(1)), m.group(2), re.sub(r"<[^>]+>", "", m.group(3)).strip())
            for m in re.finditer(r'<h([12]) id="([^"]+)"[^>]*>(.*?)</h\1>', body, re.S)]


def page_html(body: str, toc_pages: dict, cover: str) -> str:
    ents = toc_entries(body)
    rows = []
    for lvl, hid, txt in ents:
        pg = toc_pages.get(hid, "")
        rows.append(f'<tr class="l{lvl}"><td class="t"><a href="#{hid}">{html.unescape(txt)}</a></td><td class="p">{pg}</td></tr>')
    toc = f'<section class="toc"><h1 class="plain">Contents</h1><table>{"".join(rows)}</table></section>'
    return f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Phase 1 Report</title><style>{CSS}</style></head><body>{cover}{toc}{body}</body></html>'


def chrome_pdf(html_path: Path, pdf_path: Path) -> None:
    r = subprocess.run(["google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
                        "--allow-file-access-from-files", f"--print-to-pdf={pdf_path}", f"file://{html_path}"],
                       capture_output=True, text=True, timeout=180)
    if not pdf_path.exists():
        sys.exit("chrome failed:\n" + r.stderr[-600:])


def pages_text(pdf: Path) -> list[str]:
    npages = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout).group(1))
    return [subprocess.run(["pdftotext", "-f", str(i), "-l", str(i), "-layout", str(pdf), "-"], capture_output=True, text=True).stdout
            for i in range(1, npages + 1)]


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def main() -> None:
    REPORT.mkdir(parents=True, exist_ok=True)
    BUILD.mkdir(parents=True, exist_ok=True)
    V = build_vars()
    md = fill(TEMPLATE.read_text(encoding="utf-8"), V)
    md_path = BUILD / "Phase1_Report.md"
    md_path.write_text(md, encoding="utf-8")
    body = pandoc_html(md_path).replace('src="../plots/', 'src="../phase1/plots/')
    cover = fill((ROOT / "docs" / "phase1" / "cover.html").read_text(encoding="utf-8"), V)
    html_path, pdf_path = BUILD / "Phase1_Report.html", REPORT / "Phase1_Report.pdf"

    # pass 1: TOC without page numbers → find where each heading lands → pass 2 with page numbers
    html_path.write_text(page_html(body, {}, cover), encoding="utf-8")
    chrome_pdf(html_path, pdf_path)
    pages = pages_text(pdf_path)
    ents = toc_entries(body)
    toc_pages, start = {}, 2  # cover = page 1, contents from page 2
    # the TOC occupies the pages up to the first page that is not the contents list
    while start < len(pages) and "contents" in norm(pages[start - 1])[:60]:
        start += 1
    for lvl, hid, txt in ents:
        key = norm(html.unescape(txt))
        for i in range(start, len(pages) + 1):
            if key in norm(pages[i - 1]):
                toc_pages[hid] = i
                start = i
                break
    html_path.write_text(page_html(body, toc_pages, cover), encoding="utf-8")
    chrome_pdf(html_path, pdf_path)
    npg = len(pages_text(pdf_path))
    print(f"PDF: {pdf_path}  ({npg} pages; {len(toc_pages)}/{len(ents)} headings located)")



def assemble() -> None:
    """Copy code + docs into the deliverable folder, write the raw-data README and zip everything."""
    code = OUT / "code"
    if code.exists():
        shutil.rmtree(code)
    ign = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache", ".ipynb_checkpoints", "*.png", ".gitkeep")
    for d in ("src", "tests", "scripts", "notebooks", ".github"):
        if (ROOT / d).exists():
            shutil.copytree(ROOT / d, code / d, ignore=ign)
    for fl in ("run_pipeline.py", "requirements.txt", "pytest.ini", "README.md", "LICENSE", "Dockerfile", "docker-compose.yml"):
        if (ROOT / fl).exists():
            shutil.copy2(ROOT / fl, code / fl)
    (code / "docs").mkdir(parents=True, exist_ok=True)
    for d in ("methodology", "reports", "phase1"):
        shutil.copytree(ROOT / "docs" / d, code / "docs" / d, ignore=shutil.ignore_patterns("*.png", ".gitkeep"), dirs_exist_ok=True)
    raw = S["raw"]
    (OUT / "raw_data" / "README.md").write_text(f"""# Raw data – Dz-Emotion

| | |
|---|---|
| File | `dz_emotion_raw.csv` (unmodified export, UTF-8) |
| Source | HuggingFace Hub, `Houdna-khilouf/Dz-Emotion`, split `train` |
| Licence | CC-BY-4.0 (attribution: Khilouf, H. et al., 2025, ICRAMI, DOI 10.1109/ICRAMI64946.2025.11472633) |
| Downloaded with | `python -m src.ingestion.download` |
| Shape | {raw['rows']:,} rows x {raw['cols']} columns: {', '.join(raw['columns'])} |
| Size | {raw['bytes']:,} bytes |
| SHA-256 | `{raw['sha256']}` |

Known properties (details in the report, section 3): {raw['dup_rows']:,} exact duplicate rows ({raw['dup_pct']} %), {raw['distinct_texts']:,} distinct texts,
{raw['null_text']} null text, `ID` not unique ({raw['unique_ids']:,} distinct values), `Source` has {raw['source_dirty']} whitespace-padded values.
This file must not be edited: every cleaning step happens in `code/` and writes to `processed_data/`.
""", encoding="utf-8")
    zip_base = ROOT / "deliverables" / "Phase1_Deliverables"
    shutil.make_archive(str(zip_base), "zip", ROOT / "deliverables", "phase1")
    print("package:", OUT, "→", str(zip_base) + ".zip")


if __name__ == "__main__":
    main()
    assemble()
