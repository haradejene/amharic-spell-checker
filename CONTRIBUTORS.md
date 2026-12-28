# Contributors — Group 11

**Project:** Amharic Spell Checker and Homophone-Aware Correction

Each member owns a dedicated feature branch and set of modules. Please coordinate before modifying files owned by another teammate to avoid merge conflicts.

| # | Member Name | Student ID | Responsibility | Feature Branch | Assigned Files |
|---|---|---|---|---|---|
| 1 | Hermela Kassahun | Ugr /30673/15 | Data collection, preprocessing, and frequency dictionary | `feature/data-processing` | `src/data/data_loader.py`, `src/data/data_cleaner.py`, `src/data/tokenizer.py`, `src/data/frequency_dictionary.py`, `data/raw/.gitkeep`, `data/processed/.gitkeep` |
| 2 | Tsion Birhanu | Ugr /31331/15 | Homophone research and synthetic error generation | `feature/error-generation` | `src/errors/error_generator.py`, `src/errors/homophone_rules.py`, `data/homophones/homophone_pairs.json`, `data/synthetic/.gitkeep` |
| 3 | Hara Dejene | Ugr/30631/15 | Baseline spell checker and correction candidate generation | `feature/baseline-spell-checker` | `src/spellchecker/spell_checker.py`, `src/spellchecker/edit_distance.py`, `src/spellchecker/candidate_generator.py`, `tests/test_baseline.py` |
| 4 | Keneni Asefa | Ugr/30768/15 | Context-aware and homophone-aware correction | `feature/context-correction` | `src/context/language_model.py`, `src/context/context_ranker.py`, `src/context/weighted_edit_distance.py`, `tests/test_context.py` |
| 5 | Betselot Tigistu | UGR/30296/15 | Testing, evaluation, and performance analysis | `feature/evaluation` | `src/evaluation/metrics.py`, `src/evaluation/evaluator.py`, `src/evaluation/report_generator.py`, `tests/test_evaluation.py`, `data/authentic/.gitkeep`, `results/.gitkeep` |
| 6 | Ekram Abdu | UGR/30448/15 | User interface, system integration, and documentation | `feature/interface-integration` | `app/app.py`, `src/integration.py`, `README.md`, `requirements.txt` |

---

## Detailed Member Responsibilities

### Member 1: Hermela Kassahun (`Ugr /30673/15`)
- **Branch:** `feature/data-processing`
- **Assigned Files:**
  - `src/data/data_loader.py`
  - `src/data/data_cleaner.py`
  - `src/data/tokenizer.py`
  - `src/data/frequency_dictionary.py`
  - `data/raw/.gitkeep`
  - `data/processed/.gitkeep`
- **Tasks:**
  - Prepare a dataset containing at least 30,000 clean Amharic words.
  - Clean and normalize the collected text without destroying meaningful Amharic characters.
  - Tokenize the text into individual words.
  - Calculate word frequencies.
  - Generate and save the frequency dictionary as JSON.
  - Document dataset sources and permissions.

### Member 2: Tsion Birhanu (`Ugr /31331/15`)
- **Branch:** `feature/error-generation`
- **Assigned Files:**
  - `src/errors/error_generator.py`
  - `src/errors/homophone_rules.py`
  - `data/homophones/homophone_pairs.json`
  - `data/synthetic/.gitkeep`
- **Tasks:**
  - Research commonly confused Amharic letters.
  - Document actual homophone or spelling-confusion patterns.
  - Implement synthetic spelling error generation.
  - Support character substitution, insertion, deletion, and transposition.
  - Generate incorrect words paired with their correct forms.
  - Ensure synthetic training and testing examples do not overlap.

### Member 3: Hara Dejene (`Ugr/30631/15`)
- **Branch:** `feature/baseline-spell-checker`
- **Assigned Files:**
  - `src/spellchecker/spell_checker.py`
  - `src/spellchecker/edit_distance.py`
  - `src/spellchecker/candidate_generator.py`
  - `tests/test_baseline.py`
- **Tasks:**
  - Implement dictionary-based spelling detection.
  - Detect out-of-vocabulary words.
  - Implement Levenshtein edit distance.
  - Generate possible correction candidates.
  - Rank candidates using word frequency.
  - Provide Top-1 and Top-3 suggestions.

### Member 4: Keneni Asefa (`Ugr/30768/15`)
- **Branch:** `feature/context-correction`
- **Assigned Files:**
  - `src/context/language_model.py`
  - `src/context/context_ranker.py`
  - `src/context/weighted_edit_distance.py`
  - `tests/test_context.py`
- **Tasks:**
  - Implement word bigram or trigram probability calculations.
  - Develop context-aware candidate ranking.
  - Implement character-confusion-weighted edit distance.
  - Use sentence context to improve correction suggestions.
  - Compare the improved algorithm against the baseline.

### Member 5: Betselot Tigistu (`UGR/30296/15`)
- **Branch:** `feature/evaluation`
- **Assigned Files:**
  - `src/evaluation/metrics.py`
  - `src/evaluation/evaluator.py`
  - `src/evaluation/report_generator.py`
  - `tests/test_evaluation.py`
  - `data/authentic/.gitkeep`
  - `results/.gitkeep`
- **Tasks:**
  - Prepare separate testing datasets.
  - Collect authentic Amharic spelling errors with permission.
  - Calculate detection precision and recall.
  - Calculate Top-1 and Top-3 correction accuracy.
  - Evaluate synthetic and authentic errors separately.
  - Compare baseline and improved algorithms.
  - Generate evaluation reports and performance charts.

### Member 6: Ekram Abdu (`UGR/30448/15`)
- **Branch:** `feature/interface-integration`
- **Assigned Files:**
  - `app/app.py`
  - `src/integration.py`
  - `README.md`
  - `requirements.txt`
- **Tasks:**
  - Develop a simple Streamlit interface.
  - Allow users to enter Amharic sentences.
  - Display detected suspicious words.
  - Display suggested corrections.
  - Integrate the baseline and improved algorithms.
  - Write clear installation and usage documentation.
  - Ensure the application can run after the other members' modules are integrated.
