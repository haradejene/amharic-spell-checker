# Homophone Research and Synthetic Error Generation

**Owner:** Tsion Birhanu (`Ugr /31331/15`) — branch `feature/error-generation`

This document records the Amharic letter-confusion patterns used by the project and explains how synthetic spelling errors are generated. The machine-readable version of the rules is [`data/homophones/homophone_pairs.json`](../data/homophones/homophone_pairs.json).

---

## 1. Why Amharic has homophone letters

The Amharic script (Fidel) was inherited from Ge'ez. Ge'ez had several consonants that were pronounced differently, but in modern Amharic their sounds have merged. Each of them is still a separate letter, with all of its vowel orders, so a writer hears one sound but has two or three letters to choose from. The choice depends only on the writer remembering the word's traditional spelling, so the same word appears with different spellings in real text.

These extra letters (ሐ, ኀ, ሠ, ዐ, ፀ) are often described as redundant, and orthographic reform to remove them has been discussed. Edited text still uses the traditional spellings, so the spell checker keeps every letter distinct and treats a swap as a *likely confusion*, never as an automatic normalization.

## 2. Core homophone groups (used by default)

| Group | Letters (1st order) | Sound | Orders covered | Attested spelling variants |
|---|---|---|---|---|
| `ha_family` | ሀ · ሐ · ኀ | /h/ | 7 orders + labialized ሗ/ኋ | ሕዝብ / ህዝብ, ሐሳብ / ሀሳብ, ኃይል / ሃይል |
| `sa_family` | ሰ · ሠ | /s/ | 7 orders + labialized ሷ/ሧ | ሥራ / ስራ, ሰላም / ሠላም |
| `a_family` | አ · ዐ | glottal / vowel carrier | 7 orders | ዓመት / አመት, ዐይን / አይን |
| `tsa_family` | ጸ · ፀ | /tsʼ/ | 7 orders | ጸሎት / ፀሎት, ፀሐይ / ጸሐይ |

Key observations:

1. **A confusion swaps the consonant, not the vowel.** Letters are aligned by vowel order (ሰ↔ሠ, ሱ↔ሡ, … ሶ↔ሦ), because the writer hears the vowel correctly. So `ሰ` is never confused with `ሱ` by a homophone rule.
2. **The /h/ family is the largest source of variation.** It has three letters across seven orders (21 letters), and a writer can mix two letters of it in a single word (e.g. ፀሐይ → ጸሀይ swaps two letters).
3. **Many homophone errors produce real words.** When both spellings exist in the corpus (ሥራ/ስራ, ሕዝብ/ህዝብ), a dictionary lookup cannot detect the error. Only context can. The script `python -m src.errors.homophone_rules` lists every such pair found in the frequency dictionary.

## 3. Extended confusions (opt-in, lower confidence)

These are stored under `extended_confusions` in the JSON and are used only when a helper is called with `include_extended=True`.

| Group | Pattern | Example | Cost |
|---|---|---|---|
| `first_fourth_order_merger` | For the /h/ and glottal letters, the 1st order (ä) and 4th order (a) usually sound the same: ሀ/ሃ, ሐ/ሓ, ኀ/ኃ, አ/ኣ, ዐ/ዓ | ሀገር / ሃገር | 0.4 |
| `loanword_v_b` | ቨ (v) is used mostly in loanwords and is often pronounced /b/ | በ ↔ ቨ (all orders) | 0.5 |

They are kept separate because they change the vowel letter or affect only borrowed words, so treating them as cheaply as core homophones would add false candidates.

## 4. Substitution costs

`src/errors/homophone_rules.py:get_substitution_cost` resolves a cost in this order:

1. identical letters → `0.0`
2. an explicit entry in `pair_weights` (e.g. `ሰ-ሠ: 0.2`)
3. the cheapest group that contains both letters in the same order (core groups `0.25`, extended groups `0.4`–`0.5`)
4. otherwise → `1.0`

## 5. Measuring patterns in the corpus

Once `data/processed/frequency_dictionary.json` exists, run:

```bash
python -m src.errors.homophone_rules --dictionary data/processed/frequency_dictionary.json --top 30 --output results/homophone_report.json
```

The report lists:

- **letter usage per group** (token-weighted counts and shares), which shows which letter of each group writers actually prefer;
- **real-word homophone pairs**: pairs of dictionary words that differ by one homophone letter, sorted by frequency. These pairs are the test cases for real-word (valid-word) detection in `src/context/`.

## 6. Synthetic error generation

Implemented in [`src/errors/error_generator.py`](../src/errors/error_generator.py).

| Error type | Operation | Ethiopic-specific behaviour |
|---|---|---|
| `substitution` | replace one letter | 50%: same consonant, different vowel order (ሰ → ሱ, a common transliteration-keyboard slip); 50%: same vowel order, different consonant (ሰ → ለ) |
| `insertion` | add one letter | 30%: a doubled letter (repeated keystroke); otherwise a random Amharic syllable |
| `deletion` | remove one letter | only for words of 2+ letters |
| `transposition` | swap two adjacent letters | only swaps two *different* letters |
| `homophone` | swap a letter for its homophone | uses the core groups above, same vowel order |
| `real_word` | any of the above that produced another valid word | only kept with `--allow-real-words`; otherwise retried |

Guarantees:

- the incorrect word **always differs** from the correct word;
- `error_type` is the operation **actually applied** (if a homophone error is impossible for a word, the word gets another applicable type instead of a wrong label);
- (correct, incorrect) pairs are unique, and generation is reproducible with `--seed`.

## 7. Non-overlapping train / val / test splits

`generate_split_datasets` prevents leakage between splits:

1. Unique correct words are shuffled with a fixed seed and divided 80 / 10 / 10 (configurable), so **no correct word is in two splits**.
2. An incorrect form produced for one split is never reused in another split, and it never equals a correct word from another split.
3. `find_split_overlap` checks the result, and generation fails if any word string is shared between splits.

Generate the datasets with:

```bash
python -m src.data.frequency_dictionary          # Member 1: builds the dictionary
python -m src.errors.error_generator --dictionary data/processed/frequency_dictionary.json --output-dir data/synthetic --samples-per-word 2
```

This writes `data/synthetic/train.csv`, `val.csv` and `test.csv` using the schema in [`docs/dataset_documentation.md`](dataset_documentation.md). Words with frequency below `--min-frequency` (default 2) are skipped, because very rare tokens are often typos themselves. Generated CSVs are git-ignored and are reproduced from the seed.

For evaluation, load a split with `load_error_dataset_csv("data/synthetic/test.csv")` and pass it to `evaluate_system`.
