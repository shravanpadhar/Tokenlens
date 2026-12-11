# Running the Kaggle notebooks: step by step

You run both notebooks on Kaggle's free CPU (no GPU needed), download the outputs, copy them
into the repo, and commit. Allow about 1–2 hours for notebook 01 and about 15 minutes of calls
for notebook 02, spread over more than one day if Groq's free quota runs out.

---

## 0. One-time setup

1. **Kaggle account:** sign up at kaggle.com, then **Settings → Phone verification**. Notebooks
   only get internet access once your phone is verified.
2. **Groq key:** console.groq.com → **API Keys → Create API Key**. Copy it into a password manager.
3. **Groq model IDs:** open https://console.groq.com/docs/models.
   - `GROQ_MODEL_SMALL`: the smallest **non-reasoning** model listed (a Llama model, for example).
     `llama-3.1-8b-instant` was shut down on 16 Aug 2026, so don't use it.
     If the page only lists reasoning models (such as `openai/gpt-oss-*`), stop first: the "small"
     setting allows only 8 output tokens, which a reasoning model can't fit into, so
     `groq_options()` in `api/_ai.py` would need a larger limit for that model.
   - `GROQ_MODEL_REASONING`: `openai/gpt-oss-20b` (the default) if it's still listed.
4. **Recommended:** push the repo to GitHub first (`github.com/shravanpadhar/bpe-from-scratch`).
   The notebooks `git clone` it. If the clone fails they fall back to a copy of the code embedded
   in the notebook, so this is optional for notebook 01. Notebook 02 does need the real tokenizer
   from GitHub (see step 2.1).

---

## 1. Notebook 01: train and benchmark

### 1.1 Create the notebook
1. kaggle.com → **Create → New Notebook**.
2. **File → Import Notebook** → upload `notebooks/01_train_and_benchmark.ipynb` from this repo.
3. Right-hand panel → **Session options**: Accelerator **None** (CPU), Internet **On**.

### 1.2 Add the datasets (where the data comes from)
Right-hand panel → **Add Input** (older UI: **+ Add Data**) → search → click **+** on the dataset.

| Part | Dataset to add | Format | Licence |
|---|---|---|---|
| English (~7 MB used) | **wiki-text-103-raw-v1** by Luca Lullo: kaggle.com/datasets/lucalullo/wiki-text-103-raw-v1 | Parquet, `text` column | CC BY-SA 3.0 / GFDL |
| Hindi (~2 MB used) | **Hindi Wikipedia Articles - 172k** by disisbig: kaggle.com/datasets/disisbig/hindi-wikipedia-articles-172k | one `.txt` per article | see the dataset's *License* box (the 55k sibling lists CC BY-SA 4.0) |
| Code (~1 MB) | nothing to add: the notebook reads Python's own standard-library `.py` files | | PSF License |

Alternatives if one of these goes missing:
- English: `rohitgr/wikitext` (has a `wikitext-103-raw` folder).
- Hindi: `disisbig/hindi-wikipedia-articles-55k` (smaller), or
  `prateekagrawal1405/hindi-wikipedia-articles-172k-csv` (one CSV).

Without an English dataset the notebook downloads TinyShakespeare. Without a Hindi one it
falls back to the tiny committed sample and warns you; the Hindi numbers are then weak.

The notebook decides which dataset is English and which is Hindi by looking at the script.
To force it, set `EN_DIR` / `HI_DIR` in the *Configuration* cell to the folder names shown
under `/kaggle/input` in the right-hand panel.

### 1.3 Run it
- Best option: **Save Version → Save & Run All (Commit) → Save**. This runs in the background
  (no idle timeout) and keeps the outputs.
- Quick option: **Run All** in the editor, but keep the tab active.

What you should see:
- The corpus cell prints each dataset as `-> en` or `-> hi`, then sizes around
  `{'en': '7.00 MB', 'hi': '2.00 MB', 'code': '1.0x MB'}`.
- `naive ...s | optimized ...s | identical merges | speed-up xNN`.
- `merge 500/7936 ...` progress lines during full training.
- `{'en': True, 'hi': True, 'code': True, 'edge_cases': True}` for the round trip.
- `wrote /kaggle/working/findings.json and /kaggle/working/outputs.zip`.

If a cell fails, check the "Common errors" notes: Internet off, a dataset not attached, or a
secret not ticked for this notebook.

### 1.4 Download and copy the outputs
1. Open the saved version → **Output** tab → download **outputs.zip**.
2. Unzip it, for example to `Downloads\outputs`. Inside: `tokenizer.json`, `findings.json` and
   `figures\` (`compression.png`, `training_speed.png`, `token_tax.png`, `og-image.png`).
3. In PowerShell, from the repo folder (`D:\TokenLens`):

```powershell
$out = "$HOME\Downloads\outputs"
Copy-Item "$out\tokenizer.json" artifacts\tokenizer.json -Force
Copy-Item "$out\findings.json" public\data\findings.json -Force
Copy-Item "$out\figures\compression.png","$out\figures\training_speed.png","$out\figures\token_tax.png" docs\figures\ -Force
Copy-Item "$out\figures\og-image.png" public\og-image.png -Force
```

4. Check it locally: `python -m unittest discover -s tests`, then
   `python scripts/dev_server.py` and open http://localhost:8000. The yellow "Preview tokenizer"
   note should be gone and the 4K and 8K buttons enabled.
5. Commit and push, so notebook 02 can clone the real tokenizer:

```powershell
git add artifacts public/data/findings.json public/og-image.png docs/figures
git commit -m "phase 4: real tokenizer and findings from Kaggle notebook 01"
git push
```

---

## 2. Notebook 02: letter-counting experiment

### 2.1 Create the notebook and add the secrets
1. **Create → New Notebook → File → Import Notebook** → `notebooks/02_letter_counting_experiment.ipynb`.
2. **Session options**: CPU, Internet **On**.
3. **Add-ons → Secrets → Add Secret**, three times, and tick **Attach to notebook** for each:

| Label | Value |
|---|---|
| `GROQ_API_KEY` | your Groq key |
| `GROQ_MODEL_SMALL` | the small model ID from step 0.3 |
| `GROQ_MODEL_REASONING` | `openai/gpt-oss-20b` (optional; this is the default) |

Labels must match exactly. Keys never go into the notebook text itself.

### 2.2 Run it
- **Save Version → Save & Run All**. It makes 240 calls, one every 2.5 s (about 10 minutes of calls).
- If Groq's daily quota runs out, it prints `Quota reached; re-run tomorrow` and stops cleanly.
  To resume the next day:
  1. In the new session, **Add Input → Your Work / Notebook Output** → pick this notebook's
     previous version (it contains `results.jsonl`).
  2. Run again. It prints `resuming from ...` and `N calls already done`, and only makes the
     missing calls.
- At the end: `240 / 240 calls complete`, an accuracy table, and
  `wrote .../letter_count_results.json and .../demo_cache.json`.

### 2.3 Copy the outputs
Download both files from the **Output** tab, then:

```powershell
Copy-Item "$HOME\Downloads\letter_count_results.json" public\data\ -Force
Copy-Item "$HOME\Downloads\demo_cache.json" public\data\ -Force
```

---

## 3. Refresh the docs and commit

1. Regenerate the README results table, `docs/RESULTS.md` and `docs/resume_bullets.md`
   from the real numbers:

```powershell
python scripts/render_docs.py
```

   It should **not** print `(pending)` any more. If it does, one of the JSON files is still the
   placeholder.

2. Open `data/README.md` and replace the italic placeholders in the *Training corpus* table with
   what you actually used, for example:

| Part | Size | Source (Kaggle dataset) | Licence |
|---|---|---|---|
| English | ~7 MB | lucalullo/wiki-text-103-raw-v1 (WikiText-103 raw) | CC BY-SA 3.0 / GFDL |
| Hindi | ~2 MB | disisbig/hindi-wikipedia-articles-172k | as shown on the dataset page |
| Code | ~1 MB | Python standard library `.py` files | PSF License |

   The exact sizes are in `public/data/findings.json` under `corpus`.

3. Run the tests and commit:

```powershell
python -m unittest discover -s tests
```

```powershell
git add -A
git commit -m "phase 5: letter-counting results, docs filled from real data"
git push
```

4. In Kaggle, open each notebook → **Share → Public**, and put both links in the README's
   "Notebooks" line.
