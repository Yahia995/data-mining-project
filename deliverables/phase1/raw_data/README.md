# Raw data – Dz-Emotion

| | |
|---|---|
| File | `dz_emotion_raw.csv` (unmodified export, UTF-8) |
| Source | HuggingFace Hub, `Houdna-khilouf/Dz-Emotion`, split `train` |
| Licence | CC-BY-4.0 (attribution: Khilouf, H. et al., 2025, ICRAMI, DOI 10.1109/ICRAMI64946.2025.11472633) |
| Downloaded with | `python -m src.ingestion.download` |
| Shape | 6,000 rows x 5 columns: Unnamed: 0, ID, Text, Label, Source |
| Size | 595,474 bytes |
| SHA-256 | `062c2936aad453b28956c3f1116a13af99650d76da4ae31a760263ab245e9eeb` |

Known properties (details in the report, section 3): 3,199 exact duplicate rows (53.32 %), 2,800 distinct texts,
1 null text, `ID` not unique (2,829 distinct values), `Source` has 11 whitespace-padded values.
This file must not be edited: every cleaning step happens in `code/` and writes to `processed_data/`.
