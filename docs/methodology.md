# Methodology — Amharic Spell Checker and Homophone-Aware Correction

## 1. Linguistic Motivation

Amharic uses the Ethiopic (Fidel) abugida script, where each character encodes a consonant-vowel syllable. Several historically distinct Ge'ez consonant series share identical pronunciations in modern standard Amharic, creating frequent **homophone spelling confusions**, including:

- **ሀ / ሐ / ኀ** family (`/ha/`)
- **ሰ / ሠ** family (`/s/`)
- **አ / ዐ** family (glottal / vowel carriers)
- **ጸ / ፀ** family (`/ts'/`)

In addition to standard typographical errors (character substitution, insertion, deletion, and transposition), writers frequently substitute a homophone character. Sometimes this creates an out-of-vocabulary (OOV) misspelling; other times, it produces a **different valid Amharic word** that is incorrect in sentence context.

---

## 2. System Pipeline

1. **Preprocessing & Lexicon Construction (`src/data/`):**
   - Load UTF-8 Amharic text (`data_loader.py`).
   - Normalize Unicode (`NFC`) and remove noise (HTML, URLs, control chars) without altering Ethiopic characters or Amharic punctuation (`data_cleaner.py`).
   - Tokenize words while respecting whitespace and Ethiopic punctuation (`tokenizer.py`).
   - Build and persist a frequency dictionary JSON from >= 30,000 clean Amharic words (`frequency_dictionary.py`).

2. **Baseline Approach (`src/spellchecker/`):**
   - **Detection:** Dictionary lookup flags words absent from the frequency dictionary (OOV detection).
   - **Candidate Generation:** Computes standard Levenshtein edit distance (`edit_distance.py`) against known dictionary words up to `max_distance` (`candidate_generator.py`).
   - **Ranking:** Ranks candidates primarily by edit distance and corpus word frequency, returning Top-1 and Top-3 suggestions.
   - **Known Limitation:** OOV detection alone cannot catch **valid-word substitutions** (for instance, when a homophone substitution or typo accidentally forms another valid dictionary word).

3. **Improved Context-Aware & Homophone-Aware Approach (`src/context/`):**
   - **Confusion-Weighted Edit Distance (`weighted_edit_distance.py`):** Uses configurable rules in `data/homophones/homophone_pairs.json` so substituting a homophone character incurs a lower edit cost (e.g., `0.25`) than an unrelated character edit (`1.0`).
   - **N-Gram Language Model (`language_model.py`):** Trains bigram (`n=2`) or trigram (`n=3`) word probability models with smoothing over clean Amharic sentences.
   - **Context-Aware Ranking (`context_ranker.py`):** Combines contextual n-gram probabilities with weighted edit distance to re-rank candidates and support detecting valid words that are improbable in context.

4. **User Control Principle:**
   - The system presents ranked suggestions (Top-1 / Top-3) to the user instead of silently overwriting text, because morphological richness and proper nouns in Amharic can trigger legitimate OOV tokens.

---

## 3. Evaluation Strategy (`src/evaluation/`)

- **Metrics:**
  - Detection Precision, Recall, and F1 score (`calculate_detection_metrics`).
  - Correction Top-1 and Top-3 accuracy (`calculate_top_k_accuracy`).
- **Separate Reporting:** Synthetic errors (generated via `src/errors/error_generator.py`) and authentic human errors (`data/authentic/`) are evaluated **independently** so synthetic performance does not mask real-world behavior.
- **Comparison:** Baseline and improved systems are benchmarked side-by-side (`report_generator.py`) on identical test splits.
