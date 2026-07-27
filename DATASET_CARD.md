# Dataset card — Urdu threatening-language tweets

## ⚠️ Action needed before archiving

The manuscript (Section 4.1) states the model was trained/evaluated on
**14,256 tweets** (7,128 threatening / 7,128 non-threatening). The file
included in this repository (`dataset.xlsx`) has **3,564 tweets**
(1,782 / 1,782) — the size of the original Amjad et al. corpus. Before
depositing to Zenodo, confirm which file was actually used for the
results in Tables 6–9 and:

- If it's the 3,564-row file: update the manuscript's Section 4.1 to
  match, or
- If it's a larger 14,256-row file: replace `dataset.xlsx` in this
  repository with that file before archiving, so the deposited data
  matches what the paper describes.

Reviewers and the editor will check that the archived dataset's size
matches the number quoted in the text, so this needs to be resolved
first.

## Description

Urdu-language tweets labeled for a binary threatening-language
detection task.

| Column | Description |
|---|---|
| `Tweets` | Raw tweet text (Urdu script) |
| `label` | `1` = threatening, `0` = non-threatening |
| `S/G` | Threat target: individual vs. group (present in the file, **not used** in this study — TTLD addresses only the threatening/non-threatening task) |

## Provenance

This corpus builds on the Urdu threatening-tweets dataset originally
introduced in:

> Amjad, M., Ashraf, N., Zhila, A., Sidorov, G., Zubiaga, A. & Gelbukh,
> A. Threatening language detection and target identification in Urdu
> tweets. *IEEE Access* **9**, 128302–128313 (2021).
> Dataset: https://github.com/MaazAmjad/Threatening_Dataset.git

The original corpus was collected via keyword-based crawling of
Twitter over a ~20-month window (Jan 2018 – Aug 2019, overlapping
Pakistan's 2018 general election), manually annotated by three paid
Urdu-speaking annotators (Cohen's Kappa ≈ 0.90), and released as a
balanced set of 3,564 tweets (1,782 threatening / 1,782
non-threatening).

A related, larger annotation effort covering the same threatening
content is described in:

> Amjad, M. *et al.* Overview of Abusive and Threatening Language
> Detection in Urdu at FIRE 2021. *arXiv:2207.06710* (2022).

> Ullah, A. *et al.* Threatening language detection from Urdu data
> with deep sequential model. *PLOS ONE* **19**, e0290915 (2024).

**TODO (author action):** confirm which of the above is the direct
source of the 14,256-tweet set used in this study (Section 4.1 says it
was "derived" from the original corpus following the same annotation
protocol) and cite/link it explicitly here and in the manuscript's
Data Availability statement, rather than the placeholder text above.

## License

**TODO:** state the license under which you are permitted to
redistribute this dataset (check the license of the original Amjad et
al. corpus before choosing one here — e.g. many Twitter-derived
research datasets are released for research use only, which affects
what you can legally deposit).

## Splits used in this study

70% train / 10% validation / 20% test, stratified by label, with a
fixed random seed (see `config.py`, `SEED = 42`).
