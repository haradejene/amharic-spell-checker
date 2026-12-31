# Amharic Spell Checker and Homophone-Aware Correction

**Group 11 — University Natural Language Processing (NLP) Project**

---

## 1. Project Overview

**Amharic Spell Checker and Homophone-Aware Correction** is a Python NLP system designed to detect likely spelling errors in Amharic text and recommend ranked correction candidates. The project compares a dictionary-based **Baseline** spell checker with an **Improved** context-aware and homophone-aware approach, delivered with an interactive Streamlit web interface and a reproducible evaluation suite.

---

## 2. Problem Statement

Writing accurately in Amharic (Ethiopic script) poses unique challenges compared to English:
- Modern Amharic retains multiple historically distinct Ge'ez consonant families that are pronounced identically (e.g., `ሀ / ሐ / ኀ`, `ሰ / ሠ`, `አ / ዐ`, `ጸ / ፀ`), causing frequent **homophone confusions**.
- Standard spell checkers rely strictly on Out-of-Vocabulary (OOV) lookup and uniform edit distance, which fail to prioritize homophone confusions and **cannot detect valid-word substitutions** (where a typo or homophone mistake produces another valid dictionary word that does not fit the sentence).
- English-centric NLP tools and preprocessing rules often corrupt Ethiopic Unicode characters or punctuation (`።`, `፣`, `፤`, `፡`).

---

## 3. Project Objectives

1. Build a frequency dictionary using at least **30,000 words** of clean Amharic text.
2. Detect possible spelling errors using dictionary lookup and out-of-vocabulary (OOV) detection.
3. Generate correction candidates using edit distance.
4. Rank correction suggestions based on word frequency.
5. Handle commonly confused Amharic homophone letters via configurable rules.
6. Improve correction suggestions using word bigram/trigram probabilities and weighted edit distance.
7. Evaluate detection precision, recall, Top-1 accuracy, and Top-3 accuracy on synthetic and authentic error sets separately.
8. Provide a simple Streamlit user interface where users can enter Amharic text and choose from spelling suggestions.

---

## 4. Main Features

- **Ethiopic-Safe Preprocessing:** Unicode-preserving text cleaning (`NFC`), Amharic punctuation-aware tokenization, and JSON frequency dictionary builder.
- **Configurable Homophone Rules:** Editable `data/homophones/homophone_pairs.json` covering the `ሀ/ሐ/ኀ`, `ሰ/ሠ`, `አ/ዐ`, and `ጸ/ፀ` consonant families.
- **Synthetic Error Generator:** Generates substitution, insertion, deletion, transposition, and homophone errors with non-overlapping train/test dataset support.
- **Baseline Spell Checker:** OOV detection + Levenshtein edit distance + frequency ranking (Top-1 & Top-3).
- **Improved Context-Aware Checker:** Bigram/trigram language model + confusion-weighted edit distance + context ranking.
- **Evaluation Pipeline:** Precision, Recall, F1, Top-1/Top-3 accuracy, Markdown reports, and Matplotlib comparison charts.
- **Interactive UI:** Streamlit web app with **Baseline**, **Improved**, and **Compare** modes, clean highlighted review, suggestion table, corrected-text download, sample sentence dropdown, and minimal settings/status sidebar (without auto-overwriting user input).

---

## 5. System Workflow

```text
Raw Amharic Corpus ──▶ Clean & Tokenize ──▶ Frequency Dictionary (JSON, >= 30k words)
                                                     │
Input Amharic Text ──▶ Tokenize ──▶ [ Baseline (OOV + Levenshtein + Frequency) ]
                                    [ Improved (Weighted Edit Dist + N-gram Context) ]
                                                     │
                                                     ▼
                                    Suspicious Words + Top-1 / Top-3 Suggestions (UI)
```

---

## 6. Baseline Approach

The baseline system (`src/spellchecker/`) performs:
1. Tokenization of Amharic input while preserving Ethiopic characters.
2. Dictionary lookup against the frequency dictionary to flag Out-of-Vocabulary (OOV) words.
3. Candidate generation using standard Levenshtein edit distance (`max_distance=2`).
4. Candidate ranking ordered by smallest edit distance and highest corpus frequency, outputting Top-1 and Top-3 suggestions.

**Important Limitation:** OOV detection alone **cannot detect valid-word substitutions** (when a spelling or homophone error accidentally yields another valid Amharic word present in the dictionary). Context-aware correction in the improved system is designed specifically to address this limitation.

---

## 7. Improved Approach

The improved system (`src/context/`) extends the baseline with:
1. **Confusion-Weighted Edit Distance:** Uses configurable character-confusion weights so homophone substitutions cost less than arbitrary edits.
2. **Word N-Gram Language Model:** Computes smoothed bigram/trigram conditional probabilities `P(candidate | context)` from clean Amharic sentences.
3. **Context-Aware Ranking:** Scores candidates jointly by sentence context probability and weighted edit distance, enabling contextually appropriate Top-1/Top-3 recommendations and future detection of valid-word contextual errors.

---

## 8. Homophone-Aware Correction Explanation

Amharic preserves several Ge'ez consonant groups whose pronunciations merged in modern speech:
- **ሀ, ሐ, ኀ** (and their 7 vowel orders)
- **ሰ, ሠ** (and their orders)
- **አ, ዐ** (and their orders)
- **ጸ, ፀ** (and their orders)

Rather than blindly normalizing all homophones into a single letter (which destroys valid orthographic distinctions), this project keeps homophone pairs in `data/homophones/homophone_pairs.json` and uses them to generate targeted candidates and lower edit costs during ranking.

---

## 9. Evaluation Metrics

The evaluation module (`src/evaluation/`) computes:
- **Detection Precision:** Fraction of flagged words that are actual spelling errors.
- **Detection Recall:** Fraction of actual spelling errors detected by the checker.
- **Detection F1 Score:** Harmonic mean of precision and recall.
- **Top-1 Accuracy:** Percentage of errors where the exact ground-truth word is ranked first.
- **Top-3 Accuracy:** Percentage of errors where the exact ground-truth word appears within the top 3 suggestions.

**Separate Evaluation Policy:** Synthetic errors (`data/synthetic/`) and authentic human errors (`data/authentic/`) are **always evaluated separately** so real-world performance is measured honestly without synthetic bias.

---

## 10. Technologies and Dependencies

- **Python:** 3.10 or newer
- **Runtime dependencies (`requirements.txt`):**
  - `streamlit` — Interactive web user interface
  - `pandas` — Dataset and CSV handling
  - `numpy` — Numerical calculations
  - `matplotlib` — Evaluation comparison charts
- **Development dependencies (`requirements-dev.txt`):**
  - `pytest` — Unit testing
  - `pytest-cov` — Test coverage reporting
  - `ruff` — Python linting and code quality

---

## 11. Complete Installation Instructions

### 1. Clone the repository
```bash
git clone https://github.com/haradejene/amharic-spell-checker.git
cd amharic-spell-checker
```

### 2. Create a virtual environment

**Windows:**
```powershell
python -m venv venv
venv\Scripts\activate
```

**Linux / macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Upgrade pip
```bash
python -m pip install --upgrade pip
```

### 4. Install dependencies
```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

### 5. Run tests
```bash
pytest -v
```

### 6. Start the application
```bash
streamlit run app/app.py
```

### Deactivating the virtual environment
When you are finished working, deactivate the virtual environment by running:
```bash
deactivate
```

---

## 12. How to Run the Project

After activating your virtual environment and installing dependencies:
```bash
streamlit run app/app.py
```
Open the local URL displayed in your terminal (typically `http://localhost:8501`), type or paste an Amharic sentence (or pick one from the sample dropdown), choose **Baseline**, **Improved**, or **Compare**, and click **Check Spelling**.

Key UI capabilities:
- **Minimal Settings & Status Sidebar:** Adjust `max_distance` and `top_k`, and view live status for the frequency dictionary, homophone rules, and language model.
- **Clean Results & Download:** Review highlighted suspicious words and their Top-1/Top-3 suggestions in a table (including side-by-side `Baseline vs. Improved` in **Compare** mode), then expand **Corrected text & download** to export a `.txt` copy without overwriting your input.
- **Automatic Sample Fallback:** Until `data/processed/frequency_dictionary.json` is generated locally, the app automatically falls back to a small built-in sample dictionary so it always works out of the box.
- **Auto-Ready Integration (`src/integration.py`):** Resolves project-root paths reliably and automatically loads `data/processed/frequency_dictionary.json`, `data/homophones/homophone_pairs.json`, and `data/processed/language_model.json` when present via `SpellCheckerService`.

---

## 13. Repository Directory Structure

```text
amharic-spell-checker/
│
├── app/
│   ├── __init__.py
│   └── app.py
│
├── data/
│   ├── raw/
│   │   └── .gitkeep
│   ├── processed/
│   │   └── .gitkeep
│   ├── homophones/
│   │   └── homophone_pairs.json
│   ├── synthetic/
│   │   └── .gitkeep
│   └── authentic/
│       └── .gitkeep
│
├── src/
│   ├── __init__.py
│   ├── integration.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── data_loader.py
│   │   ├── data_cleaner.py
│   │   ├── tokenizer.py
│   │   └── frequency_dictionary.py
│   ├── errors/
│   │   ├── __init__.py
│   │   ├── error_generator.py
│   │   └── homophone_rules.py
│   ├── spellchecker/
│   │   ├── __init__.py
│   │   ├── spell_checker.py
│   │   ├── edit_distance.py
│   │   └── candidate_generator.py
│   ├── context/
│   │   ├── __init__.py
│   │   ├── language_model.py
│   │   ├── context_ranker.py
│   │   └── weighted_edit_distance.py
│   └── evaluation/
│       ├── __init__.py
│       ├── metrics.py
│       ├── evaluator.py
│       └── report_generator.py
│
├── tests/
│   ├── __init__.py
│   ├── test_baseline.py
│   ├── test_context.py
│   └── test_evaluation.py
│
├── results/
│   └── .gitkeep
│
├── docs/
│   ├── methodology.md
│   ├── dataset_documentation.md
│   └── contribution_guidelines.md
│
├── .github/
│   └── workflows/
│       └── tests.yml
│
├── .gitignore
├── .python-version
├── requirements.txt
├── requirements-dev.txt
├── README.md
└── CONTRIBUTORS.md
```

---

## 14. Group Members and File Ownership

| Member | Student ID | Responsibility | Branch | Assigned Files |
|---|---|---|---|---|
| **Hermela Kassahun** | `Ugr /30673/15` | Data collection, preprocessing, and frequency dictionary | `feature/data-processing` | `src/data/data_loader.py`, `src/data/data_cleaner.py`, `src/data/tokenizer.py`, `src/data/frequency_dictionary.py`, `data/raw/.gitkeep`, `data/processed/.gitkeep` |
| **Tsion Birhanu** | `Ugr /31331/15` | Homophone research and synthetic error generation | `feature/error-generation` | `src/errors/error_generator.py`, `src/errors/homophone_rules.py`, `data/homophones/homophone_pairs.json`, `data/synthetic/.gitkeep` |
| **Hara Dejene** | `Ugr/30631/15` | Baseline spell checker and candidate generation | `feature/baseline-spell-checker` | `src/spellchecker/spell_checker.py`, `src/spellchecker/edit_distance.py`, `src/spellchecker/candidate_generator.py`, `tests/test_baseline.py` |
| **Keneni Asefa** | `Ugr/30768/15` | Context-aware and homophone-aware correction | `feature/context-correction` | `src/context/language_model.py`, `src/context/context_ranker.py`, `src/context/weighted_edit_distance.py`, `tests/test_context.py` |
| **Betselot Tigistu** | `UGR/30296/15` | Testing, evaluation, and performance analysis | `feature/evaluation` | `src/evaluation/metrics.py`, `src/evaluation/evaluator.py`, `src/evaluation/report_generator.py`, `tests/test_evaluation.py`, `data/authentic/.gitkeep`, `results/.gitkeep` |
| **Ekram Abdu** | `UGR/30448/15` | User interface, integration, and documentation | `feature/interface-integration` | `app/app.py`, `src/integration.py`, `README.md`, `requirements.txt` |

See [CONTRIBUTORS.md](CONTRIBUTORS.md) for full task lists.

---

## 15. GitHub Collaboration Workflow

To keep our shared repository clean and conflict-free:
- Every member works on their assigned `feature/...` branch.
- Every member commits regularly with clear commit messages.
- Every member pushes their branch to GitHub.
- Every member creates a Pull Request targeting `main`.
- Changes are reviewed before merging into `main`.
- **Do not directly push unfinished code to `main`.**

See [docs/contribution_guidelines.md](docs/contribution_guidelines.md) for step-by-step Git commands and merge conflict resolution instructions.

---

## 16. Testing Instructions

Run all unit tests locally (tests are self-contained and do not depend on the 30,000-word dataset):
```bash
pytest -v
```
Run with coverage and linting:
```bash
pytest -v --cov=src --cov-report=term-missing
ruff check src tests app
```
Continuous integration automatically runs `ruff` and `pytest` on pushes and Pull Requests via `.github/workflows/tests.yml`.

---

## 17. Dataset Download, Setup, and Ethical Considerations

### 17.1 Dataset Source

The project uses the **Amharic Corpus** published by Seid Muhie Yimam on Mendeley Data.

- **Dataset website:** https://data.mendeley.com/datasets/dtywyf3sth/1
- **DOI:** https://doi.org/10.17632/dtywyf3sth.1
- **License:** CC BY 4.0
- **Publisher:** Mendeley Data
- **Version:** 1

**Important:** The raw dataset is not stored directly in this GitHub repository because of its large file size. Each contributor must download the dataset from the source above.

### 17.2 Download and Organize the Dataset

1. Open the [Amharic Corpus dataset on Mendeley Data](https://data.mendeley.com/datasets/dtywyf3sth/1).
2. Download the dataset files.
3. Extract the downloaded files if they are compressed.
4. Place the following files inside the project's `data/raw/am-model-corpus/` directory:

```text
data/
└── raw/
    └── am-model-corpus/
        ├── train.txt
        ├── test.txt
        └── valid.txt
```

Do not modify the original raw dataset files.

### 17.3 Generate the Frequency Dictionary

After downloading the dataset and placing the files in the correct directory:

1. Activate your Python virtual environment.
2. Install the project dependencies.
3. Run the following command from the project root:

```bash
python -m src.data.frequency_dictionary
```

This command processes the training corpus and generates:

```text
data/processed/frequency_dictionary.json
```

The generated dictionary contains Amharic words and their frequency counts. It is used by the spell-checking system.

**Note:** The generated frequency dictionary is not committed to GitHub. Each contributor can generate their own local copy using the command above.

### 17.4 Dataset Requirements and Ethical Considerations

- **Minimum Corpus Target:** At least 30,000 clean Amharic words in `data/processed/`.
- **Data Separation:** Raw files (`data/raw/`) remain untouched and separate from processed artifacts (`data/processed/`).
- **Non-Overlapping Splits:** Synthetic training and testing datasets must have zero word overlap.
- **Authentic Error Ethics:** Real-world Amharic errors in `data/authentic/` must be collected with explicit permission, anonymized where needed, and never fabricated.
- **Dataset Attribution:** Contributors must respect the CC BY 4.0 license and provide appropriate attribution when redistributing or using the dataset.
- See [docs/dataset_documentation.md](docs/dataset_documentation.md) for exact JSON/CSV schemas and source documentation.

---

## 18. Current Development Status

- [x] Project architecture, shared module contracts, and GitHub CI workflow initialized
- [x] Foundational Python modules, configurable homophone rules, Streamlit UI shell, and unit tests created
- [ ] **Member 1:** Collect >= 30,000 Amharic words and generate `data/processed/frequency_dictionary.json`
- [ ] **Member 2:** Expand empirical homophone rules and generate non-overlapping synthetic train/test CSVs
- [ ] **Member 3:** Benchmark and optimize baseline candidate search on the full lexicon
- [ ] **Member 4:** Train full n-gram model and implement valid-word contextual error detection
- [ ] **Member 5:** Collect authentic Amharic errors with permission and generate comparative evaluation reports/charts
- [x] **Member 6:** Build clean Streamlit UI (Baseline/Improved/Compare, highlighted review, suggestion table, corrected-text download, minimal sidebar), upgrade `src/integration.py` with project-root paths and optional JSON language model loading, and update documentation (auto-activates once final `data/processed/` artifacts are generated locally)

---

## 19. Future Improvements

- Bidirectional context scoring (using both left and right sentence context) and trigram/backoff smoothing.
- Morphological stem/affix awareness for Amharic prefixes and suffixes.
- Fast candidate indexing (e.g., BK-trees or SymSpell) for sub-millisecond lookup on large vocabularies.
- Interactive click-to-replace suggestions and highlighted spans inside the Streamlit editor.
