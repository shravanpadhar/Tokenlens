# Data

| File | What | Licence |
|---|---|---|
| `sample_en.txt` | ~16 KB English essay about tokenization, written for this project (used by tests) | CC0 |
| `sample_hi.txt` | ~5 KB Hindi text written for this project (used by tests) | CC0 |
| `words_letter_count.json` | 60 words for the letter-counting experiment (40 tricky, 20 controls) | CC0 |

## Training corpus (not committed)

The ~10 MB training corpus is assembled inside Kaggle notebook 01 and never committed
(`data/corpus/` is git-ignored). Sources used for the published results (run of 2026-12-11):

| Part | Size | Source (Kaggle dataset) | Licence |
|---|---|---|---|
| English | 7.00 MB | [lucalullo/wiki-text-103-raw-v1](https://www.kaggle.com/datasets/lucalullo/wiki-text-103-raw-v1) (WikiText-103 raw, from English Wikipedia) | CC BY-SA 3.0 / GFDL |
| Hindi | 2.00 MB | [disisbig/hindi-wikipedia-articles-172k](https://www.kaggle.com/datasets/disisbig/hindi-wikipedia-articles-172k) (cleaned Hindi Wikipedia articles) | Wikipedia text, CC BY-SA (see the dataset page) |
| Code | 1.00 MB | Python 3.13 standard library `.py` files from the Kaggle image | PSF License |

Each source is split 90% train / 10% held out; all compression and token-tax numbers use the held-out part.

If no English dataset is attached, the notebook falls back to TinyShakespeare
(karpathy/char-rnn, public domain text).
