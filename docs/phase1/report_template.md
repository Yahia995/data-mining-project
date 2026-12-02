# Summary {.unnumbered}

This report covers the first phase of our data mining project: business understanding, data collection, data understanding and data preparation. The project is about recognising emotions in comments written in Algerian Darija (anger, disgust, fear, happiness, sadness, surprise) and about finding out which emotions a model can tell apart and which it mixes up.

We use the Dz-Emotion dataset from the HuggingFace Hub. It is advertised as 6,000 comments, balanced across six classes. In practice it holds only **{{raw_distinct}} different texts**: {{raw_dup_rows}} rows ({{raw_dup_pct}} %) are exact copies of other rows. Once the copies are removed the classes are still balanced ({{clean_min}} to {{clean_max}} comments each), but the dataset is less than half as large as we assumed, and a test set of {{n_test}} comments only gives an accuracy margin of about ±{{ci_pp}} points.

Two other things we found will shape the next phases. The platform a comment comes from is linked to its label (Cramér's V = {{cramers_v}}), so a model could learn the platform instead of the emotion. And the vocabulary is very sparse: {{v_hapax_clean}} % of the {{v_clean_types}} word forms appear only once.

For the preparation step we wrote a validation contract with 14 rules, an Arabic normalisation step and a stratified train/validation/test split. All of it is tested ({{tests}} tests) and runs from one script. The raw data, the code, 14 plots and this report make up the deliverables (Appendix).

# 1 Business understanding

## 1.1 Context and problem

A large part of Algerian social media is written in Algerian Darija. It is a spoken dialect with no standard spelling: the same word can be written several ways, Arabic script is mixed with Latin letters (Arabizi), and French and Berber words are borrowed freely. Tools and data for Darija are scarce compared with Modern Standard Arabic or with Egyptian and Levantine dialects.

Companies, public services and moderators receive far more comments than anyone can read. It helps to know not just whether a comment is positive or negative but what it expresses: an angry customer needs compensation, a frightened one needs reassurance. We use this as motivation only; the project is an academic study and has no client.

The task is: *given a short Darija comment, predict which of six Ekman emotions it expresses* (anger, disgust, fear, happiness, sadness, surprise). Each comment has exactly one label and we use text only. This is different from sentiment analysis. A sentiment classifier puts anger, disgust, fear and sadness into one "negative" class and has no good place for surprise, which can be positive or negative. Our research question is:

> *Can we build a reproducible pipeline that classifies emotions in Arabic social-media text, and which emotions are reliably detectable and which remain ambiguous?*

We split it into five sub-questions: whether the pipeline is reproducible, how much classical classifiers beat a majority baseline, whether emotion-lexicon features help, which emotion pairs are confused and why, and (optionally) how well a Darija model transfers to other Arabic data. The full formulation is in `docs/methodology/methodology.md`.

## 1.2 Why machine learning and data mining

Hand-written rules would not work well here. There is no large Darija emotion lexicon, spelling varies a lot, and most word forms in our data occur once (§3.2). A supervised classifier can learn from the labelled examples we do have, and classical algorithms (logistic regression, naive Bayes, linear SVM, random forest) are a good fit for short texts and a few thousand examples. We keep fine-tuning a transformer such as AraBERT as an optional extra, because the dataset is small and we have no GPU.

Data mining matters because the goal is not only a score. We want to know which words go with which emotion and where the model gets confused, and that needs exploration and error analysis, not just training.

## 1.3 Objectives and success criteria

We want (1) a pipeline anyone can run from the repository, (2) a prediction service (API and dashboard) built on it, and (3) a clear answer to which emotions are detectable. The main metric is macro-F1, so that no class can hide behind the others. We fixed the success criteria before looking at the data:

| ID | Criterion | Minimum | Target | Status |
|---|---|---|---|---|
| H1 | Pipeline runs end to end | exit code 0, &lt; 60 s | &lt; 30 s | at Gate G3 |
| H2 | Best model beats the majority baseline (test macro-F1) | &gt; 0.40 (chance ≈ 0.17) | ≥ 0.60 | Phase 2 |
| H3 | Linear SVM versus other models | within 0.02 macro-F1 | best model | Phase 2 |
| H4 | Gain from lexicon features | ΔF1 &gt; 0 | ≥ 0.02 | Phase 2 |
| H5 | Ambiguity analysis | pairwise errors listed | top-3 error modes | Phase 2 |
| H6 | Data quality | completeness ≥ 99 %, validity ≥ 95 % | 100 % | **met** |

## 1.4 Scope and constraints

In scope are the Dz-Emotion comments, the six classes, a validated and seeded pipeline, classical models with n-gram, lexicon and stylistic features, error analysis, and a small API and dashboard. Out of scope are multi-label emotions, valence-arousal regression, speech or images, and collecting or annotating new data.

We are two people working for one semester, with a deadline of 29 November 2026, free tools, no GPU, and public data only. Every random step uses seed 42. We assume the labels are reliable and that the platform mix says nothing about the label; §3 shows the second assumption is only partly true.

## 1.5 Risks

{{TABLE:risks}}

## 1.6 Project plan

We follow CRISP-DM (Chapman et al., 2000) with six quality gates (G1 to G3 and G5 to G7) that must be passed before the next phase. G1 (research question and scope) was approved on 28 September 2026 and G2 (data quality) on 3 October 2026; §3.3 re-checks G2. Yahia Achouri works mainly on the pipeline, API and deployment; Mohamed Bouchoucha on data quality, the data contract and evaluation. Tasks are tracked in Linear, and every change goes through a GitHub pull request and the CI workflow.

![Figure 1 – The four CRISP-DM steps covered here and where they live in the repository.](../plots/fig01_phase1_overview.png){width=62%}

| Iteration | Dates (2026) | Content | Gate |
|---|---|---|---|
| Discovery and data foundation | 26 Sep – 4 Oct | research question, dataset choice, repository, CI, download, inspection, data contract, quality report | G1, G2 |
| Preprocessing wrap-up | until 9 Nov | normalisation, cleaning, split, unit tests, this report | – |
| Features and modelling | 9 – 16 Nov | TF-IDF, ArSEL features, orchestrator, baseline and four classifiers | G3 |
| Evaluation and API | 16 – 23 Nov | model comparison, confusion and error analysis, prediction pipeline, FastAPI | G5 |
| Dashboard and delivery | 23 – 29 Nov | Streamlit dashboard, Docker, API tests, final reproducibility test | G6, G7 |

![Figure 2 – Project plan. The remaining work was re-planned on 8 November into three weekly iterations ending on 29 November.](../plots/fig02_project_timeline.png){width=92%}

# 2 Data collection

## 2.1 Candidate sources

We scored three corpora on seven weighted criteria (dialect 20 %, class balance 20 %, taxonomy 15 %, programmatic access 15 %, annotation quality 10 %, modelling feasibility 10 %, licence 10 %). The scores are our own judgement from the dataset documentation (`docs/methodology/dataset_evaluation.md`).

| Candidate | Size | Variety | Labels | Score | Decision |
|---|---|---|---|---|---|
| **Dz-Emotion** | 6,000 | Algerian Darija | 6 Ekman | **94.5** | **primary dataset** |
| SemEval-2018 E-c (Arabic) | 4,381 | MSA, mixed dialects | 11, multi-label | 76.5 | secondary test (optional) |
| AETD | 10,065 | Egyptian | 7 + none | 52.0 | rejected |

AETD was rejected because over 40 % of it is "none", it is the wrong dialect and its files are unversioned. We also plan to use the ArSEL lexicon (32,000+ lemmas) for features. Two scores deserve a caveat: annotation quality (4.5 / 5) was given without any published agreement figure, so we treat it as provisional, and class balance (5 / 5) holds only after removing duplicates (§3.2).

## 2.2 The chosen dataset

Dz-Emotion (Khilouf et al., 2025) is on the HuggingFace Hub as `Houdna-khilouf/Dz-Emotion` under the CC-BY-4.0 licence. According to its card it has 6,000 comments from YouTube, Facebook and Instagram, annotated by hand with Ekman's six emotions, 1,000 per class. The card does not give the collection period, the annotation guidelines, the number of annotators or any agreement score, and it does not explain the `Source` codes. We see `F`, `I` and `Y`, which probably mean Facebook, Instagram and YouTube, but that is our guess.

## 2.3 How we collected it

Collection is scripted. `src/ingestion/download.py` loads the dataset with the `datasets` library, saves the `train` split as a CSV and prints a short log (time, rows, columns). The same step runs in CI. The raw file is never edited, and its SHA-256 checksum is recorded in the appendix so changes can be detected. The dataset card describes an 80/20 split, but the `train` split we downloaded already has all {{raw_rows}} rows, so we treat the file as the single source and make our own split (§4.4).

The raw file is `raw_data/dz_emotion_raw.csv` ({{raw_kb}} KB, {{raw_rows}} rows, {{raw_cols}} columns). ArSEL and SemEval are chosen but not downloaded yet; they are needed in the next iteration.

## 2.4 Legal and ethical points

CC-BY-4.0 requires attribution (see References). The comments are public but can contain insults, sensitive topics and user mentions. We do not try to identify anyone, the cleaning step removes URLs, e-mail addresses and mentions, and the report quotes only a few neutral examples.

# 3 Data understanding

## 3.1 What the data looks like

{{TABLE:raw_schema}}

Two columns are not what they seem. `Unnamed: 0` is just a row index, and `ID` has only {{raw_unique_ids}} distinct values for {{raw_rows}} rows, so it cannot be used as a key. The sample below has one comment per class; the translations are ours and approximate.

{{TABLE:samples}}

## 3.2 Exploration

**Duplicates and balance.** Only {{raw_distinct}} of the {{raw_rows}} rows have a different text. {{raw_once}} texts appear once and {{raw_repeated}} appear between two and {{raw_max_repeat}} times (Figure 4). No text has two different labels, so these are plain copies. They were removed evenly from every class ({{dup_min}} to {{dup_max}} per class), which is why the classes stay balanced (ratio {{clean_ratio}} : 1). Chance level is therefore about {{chance_pct}} %, and always predicting the biggest class would give {{majority_share}} %.

This matters for the split. If we had split the raw file at random, copies of the same comment would land in both train and test and every score would be inflated. We remove duplicates first (§4.4).

![Figure 3 – From the raw file to the clean dataset (left) and class sizes before and after removing duplicates (right).](../plots/fig03_record_funnel_and_class_balance.png)

![Figure 4 – How many times each text appears in the raw file.](../plots/fig04_duplicate_multiplicity.png){width=75%}

{{TABLE:class_counts}}

**Platform.** The platform codes are not spread evenly over the emotions (Figure 5). {{fear_Y}} % of the *Fear* comments come from source `Y`, while *Disgust* comes mostly from `I` ({{disgust_I}} %). A χ² test gives {{chi2}} on 10 degrees of freedom and Cramér's V = {{cramers_v}}, a moderate association. Comment style differs between platforms, so a model might pick up "this looks like platform Y" instead of "this sounds afraid". We will not use `Source` as a feature and will report scores per platform.

![Figure 5 – Share of each platform code within each emotion.](../plots/fig05_source_by_emotion.png){width=86%}

**Length.** The comments are short: median {{med_chars}} characters or {{med_words}} words, 95 % under {{p95_chars}} characters, and {{one_word}} are a single word (Figure 6). *Anger* and *Sadness* are the longest classes (median 9 words) and *Disgust*, *Happy* and *Surprise* the shortest (median 6). Short texts give a bag-of-words model little to work with.

![Figure 6 – Text length (left) and word count by emotion (right).](../plots/fig06_length_distribution.png)

**Script and style.** {{ar_only_pct}} % of the comments use Arabic script only. {{latin_n}} are written only in Latin letters (Arabizi or French) and {{mixed_n}} mix both; most of the Latin-only ones are labelled *Happy* ({{happy_latin}} % of that class), for example the French *Elle a l'air très gentille*. Punctuation and emojis differ a lot between classes (Figure 7). {{q_surprise}} % of *Surprise* comments contain a question mark, against at most {{q_other_max}} % in any other class. Emojis appear in {{emoji_all}} % of all comments, but in {{emoji_happy}} % of *Happy* and {{emoji_anger}} % of *Anger*. These signs carry emotion, so the cleaning step keeps them.

![Figure 7 – Share of comments containing each stylistic marker, by emotion.](../plots/fig07_stylistic_markers.png)

**Vocabulary.** After normalisation the corpus has {{v_tokens}} word tokens and {{v_clean_types}} distinct word forms, and {{v_hapax_clean}} % of those forms occur only once. Most words in a new comment will therefore be rare or unseen, which is the main modelling difficulty. To find the words that characterise each emotion we used a weighted log-odds ratio with an informative prior (Monroe et al., 2008), which does not favour common function words (Figure 8).

![Figure 8 – The eight most characteristic words of each emotion (n = number of comments in the class containing the word). Forms are shown after normalisation.](../plots/fig08_distinctive_terms_per_emotion.png)

The result reads naturally. *Surprise* is marked by question words (<span class="ar">علاش، علاه، كيفاش، واش</span>, "why", "how", "what") and question marks. *Sadness* and *Happy* are marked by religious phrases: supplication and pity (<span class="ar">ربي، يارب، مسكين، حسبنا الله ونعم الوكيل</span>) for sadness, blessing and praise (<span class="ar">يبارك، ما شاء الله، افضل</span>) for happiness. *Fear* is marked by <span class="ar">رعب</span> ("terror") and storytelling words, *Disgust* by disapproval (<span class="ar">التفاهة، كارثة</span>, "nonsense", "disaster"). The word <span class="ar">الله</span> occurs in 120 *Happy* and 123 *Sadness* comments, so the same word expresses opposite emotions, an obvious source of confusion.

## 3.3 Data quality

We checked eleven aspects on the raw file and on the clean data. The pipeline's 14 validation rules cover most of them; near-duplicates, label conflicts and the platform link were added for this report.

{{TABLE:scorecard}}

For near-duplicates we compared TF-IDF vectors (word 1–2-grams, full vocabulary) of the {{clean_rows}} clean comments. {{nd85_pairs}} pairs ({{nd85_docs}} comments, {{nd85_pct}} %) have cosine similarity above 0.85 and {{nd7_pairs}} pairs are above 0.70 (Figure 9). A typical comment has a nearest neighbour at similarity {{nn_median}}, so the data are otherwise diverse, and since {{nd85_cross}} of the {{nd85_pairs}} close pairs fall in different splits, the effect on scores is negligible.

![Figure 9 – Similarity of each comment to its nearest neighbour (left) and number of near-duplicate pairs (right).](../plots/fig09_near_duplicates.png)

Re-checking the earlier quality report turned up two corrections. First, that report gave a near-duplicate rate of 4.1 % using a TF-IDF vocabulary capped at 1,500 features. On the same 1,000-comment sample that setup gives {{chk_capped}} pairs above 0.85, but the full vocabulary gives {{chk_full}}: capping makes short texts look alike, so the 4.1 % was an artefact. Second, one pair of comments differs only by a trailing space and has two different labels (disgust and sadness). It survived de-duplication because the contract compares exact strings.

The team's earlier manual check of 50 comments found natural Darija in 48 and label agreement in 46; the four disagreements were *Sadness*/*Anger* borderline cases. With 50 comments, these figures are only rough.

## 3.4 What this means for us

- The real sample is {{raw_distinct}} comments, so we remove duplicates before splitting, report uncertainty (about ±{{ci_pp}} points on the test set) and prefer simple, regularised models.
- The platform is linked to the label, so `source` is never a feature and we report scores per platform.
- Comments are short and the vocabulary is sparse, so we will combine word and character n-grams and add lexicon features.
- Punctuation and emojis carry emotion, so we keep them and add simple stylistic features.
- Expect *Happy*/*Sadness* confusion, and check whether *Surprise* is really learned as "a question".

# 4 Data preparation

The steps below are implemented in `src/validation/` and `src/preprocessing/` and run by `run_pipeline.py` (Figure 10).

![Figure 10 – The data preparation pipeline.](../plots/fig10_preparation_pipeline.png)

## 4.1 Cleaning

The data contract (`docs/methodology/data_contract.md`, `src/validation/contract.py`) turns our quality requirements into 14 rules. Each rule either drops a record, flags it and keeps it, or stops the pipeline.

{{TABLE:rules}}

We drop the null text (a record without input is useless) and the exact duplicates (they add nothing and would leak across the split), keeping the first copy. Short texts and texts without Arabic script are only flagged: the 28 non-Arabic comments are mostly Arabizi or French, which is real Darija usage. Because `ID` is not unique, we replace it with a sequential id. The pipeline stops if the schema is wrong, fewer than 2,500 records remain or a class has fewer than 400, so a bad download cannot pass silently.

## 4.2 Transformation

Text is normalised so that spelling variants become one form, but nothing that carries emotion is removed. The rules remove diacritics and tatweel, unify alef variants, alef maksura and teh marbuta, shorten repeated letters (3 or more become 2), and remove URLs, mentions and e-mail addresses. The table shows how many comments each rule changes, followed by four examples.

{{TABLE:ops}}

{{TABLE:before_after}}

The rules change {{changed_pct}} % of the comments, but the vocabulary shrinks only from {{v_raw_types}} to {{v_clean_types}} word forms (−{{v_reduction}} %) and the share of one-off forms from {{v_hapax_raw}} % to {{v_hapax_clean}} % (Figure 11). The main variation in Darija spelling (vowels, dialect prefixes, French loans) is not covered by these rules, which is why we plan character n-grams and lexicon features.

![Figure 11 – Effect of normalisation on the vocabulary.](../plots/fig11_vocabulary_before_after.png){width=72%}

We keep punctuation, digits and emojis because they are informative (§3.2), and we do not remove stop words: in short texts, particles such as <span class="ar">لا</span> ("no") and <span class="ar">واش</span> ("what") are strong signals. Tokenisation splits on whitespace and stores the tokens as a JSON list.

## 4.3 Integration and enrichment

There is a single source, so integration is simple. We merged the three platforms into one table, dropped the export artefact `Unnamed: 0`, renamed the columns, mapped `Happy` to the canonical class and to an integer id (anger 0, disgust 1, fear 2, happy 3, sadness 4, surprise 5), and re-indexed the ids. The processed file has nine columns: `id`, `text_raw`, `text_clean`, `text_tokens`, `emotion`, `emotion_id`, `text_length`, `word_count` and `source`.

The enrichment done so far is these derived columns. Lexicon and n-gram features are planned but not built: ArSEL scores per comment as an 8-value vector plus a coverage rate (to be checked, since a mostly MSA lexicon may cover Darija poorly), counts of "?", "!" and emojis, and TF-IDF on word and character n-grams.

## 4.4 Train, validation and test split

The {{clean_rows}} clean comments are split 70 / 15 / 15 with `random_state = 42`, stratified by emotion. Because the split comes after de-duplication, no text appears in more than one set ({{overlap_tt}} overlaps).

{{TABLE:split}}

The splitter also tries to stratify by platform, but it falls back to emotion only when a group has fewer than two records. That happens here because of padded `Source` values (§4.6): there are {{n_strata}} groups and the smallest has {{min_stratum}} comment. The platform mix is therefore only roughly the same in the three sets.

![Figure 12 – Class counts in the train, validation and test sets.](../plots/fig12_split_distribution.png){width=80%}

## 4.5 Testing and reproducibility

{{tests}} automated tests pass (`pytest tests/`); they cover the normalisation functions, every contract rule and the split. A GitHub Actions workflow downloads the data, runs the validation and `run_pipeline.py`, checks that the output files exist and runs the tests on every push. The seed is fixed, library versions are pinned in `requirements.txt`, and the raw file's checksum is recorded. The statistics and plots in this report are produced by a script (Appendix), so they can be recreated.

## 4.6 Limitations

1. The sample is small ({{clean_rows}} comments), so confidence intervals are wide. We will add cross-validation on train and validation.
2. No annotation guidelines or agreement scores are published, and our own check covers only 50 comments.
3. The platform–label link is documented but not removed.
4. The duplicate rules compare exact strings (one conflicting pair survives) and `Source` keeps padding ({{src_dirty_clean}} comments), which switches off platform stratification. Stripping whitespace before validation fixes both; we will add it with a test.
5. Tokenisation is by whitespace, so punctuation stays attached to words. A punctuation-aware tokeniser is planned.

# 5 Conclusion

Phase 1 gave us a defined problem and plan, a scripted data source, a quality-checked dataset and a tested preparation pipeline. The audit changed our picture of the data in three ways: there are {{clean_rows}} real comments, not 6,000; the platform is linked to the label; and some emotions are marked by simple surface signs (questions, emojis, religious formulas), so the interesting analysis will be in the confusions. Gates G1 and G2 stand, with the two corrections in §3.3.

Next, from 9 to 29 November: strip whitespace in the contract and add tests; build word and character TF-IDF and ArSEL features and finish the orchestrator (G3); train the baseline and four classifiers; evaluate with macro-F1, confusion matrices and error analysis, including scores per platform and a check of the "Surprise means question" shortcut (G5); then build the API and dashboard, package them with Docker and run the final reproducibility test (G6, G7).

# References {.unnumbered}

1. Khilouf, H., Ziani, A., Ahmed Malek, N., Schwab, D., Yakoubi, M. A. (2025). *Dz-Emotion: An Algerian Dialect Dataset for Text-Based Emotion Detection.* 2025 ICRAMI, Sousse. DOI 10.1109/ICRAMI64946.2025.11472633. huggingface.co/datasets/Houdna-khilouf/Dz-Emotion (CC-BY-4.0).
2. Ekman, P. (1992). An argument for basic emotions. *Cognition & Emotion*, 6(3–4), 169–200.
3. Mohammad, S. M., Bravo-Marquez, F., Salameh, M., Kiritchenko, S. (2018). SemEval-2018 Task 1: Affect in Tweets. *Proceedings of SemEval-2018*.
4. Chapman, P., et al. (2000). *CRISP-DM 1.0: Step-by-step data mining guide.* CRISP-DM Consortium.
5. Monroe, B. L., Colaresi, M. P., Quinn, K. M. (2008). Fightin' words: lexical feature selection and evaluation for identifying the content of political conflict. *Political Analysis*, 16(4), 372–403.
6. ArSEL, Arabic Sentiment and Emotion Lexicon: github.com/Husseinjd/ArSEL (as listed in the project's dataset evaluation).

# Appendix – Deliverables and how to reproduce {.unnumbered}

| Deliverable | Location | Content |
|---|---|---|
| Raw data files | `raw_data/` | `dz_emotion_raw.csv` ({{raw_rows}} × {{raw_cols}}) and a README with provenance and checksum |
| Processed data | `processed_data/` | `dz_emotion_processed.csv` ({{clean_rows}}), `train.csv`, `val.csv`, `test.csv` |
| Project code | `code/` | `src/`, `tests/` ({{tests}} tests), `scripts/`, `run_pipeline.py`, `requirements.txt`, CI workflow, docs |
| Plots | `plots/` | `fig01` to `fig14` (PNG) |
| Report | `report/Phase1_Report.pdf` | this document |

```
pip install -r requirements.txt          # Python 3.11
python -m src.ingestion.download         # raw data
python run_pipeline.py                   # validate, normalise, split
python -m pytest tests/                  # {{tests}} tests
python scripts/build_phase1_package.py   # statistics and plots
python scripts/render_phase1_report.py   # this PDF (needs pandoc and Google Chrome)
```

SHA-256 of the raw file: `{{raw_sha256}}`
