# Data

| File | What | Licence |
|---|---|---|
| `sample_en.txt` | ~16 KB English essay about tokenization, written for this project (used by tests) | CC0 |
| `sample_hi.txt` | ~5 KB Hindi text written for this project (used by tests) | CC0 |
| `words_letter_count.json` | 60 words for the letter-counting experiment (40 tricky, 20 controls) | CC0 |

## Training corpus (not committed)

The ~10 MB training corpus is assembled inside Kaggle notebook 01 and never committed
(`data/corpus/` is git-ignored). Fill in this table after the Kaggle run:

| Part | Size | Source (Kaggle dataset) | Licence |
|---|---|---|---|
| English | ~7 MB | _e.g. WikiText-103 (fill in the dataset you added)_ | _e.g. CC BY-SA 3.0_ |
| Hindi | ~2 MB | _e.g. a Hindi Wikipedia dump (fill in)_ | _e.g. CC BY-SA_ |
| Code | ~1 MB | Python standard library `.py` files from the Kaggle image | PSF License |

If no English dataset is attached, the notebook falls back to TinyShakespeare
(karpathy/char-rnn, public domain text).
