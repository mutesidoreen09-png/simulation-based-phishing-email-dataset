# SeqGAN pipeline: from generating emails to running the experiment

This document explains, step by step, what happens when you run the two
SeqGAN scripts in this project:

1. `generate_seqgan_emails.py` – learns from real phishing emails and writes
   new **synthetic phishing emails** to a CSV file.
2. `seqgan_experiment.py` – trains phishing classifiers on real and/or
   synthetic data at controlled phishing ratios and measures how well they
   detect phishing in **real, held-out emails**.

The purpose of the pipeline is defensive: to find out whether synthetic
phishing emails help a classifier detect real phishing.

---

## 1. The big picture

```
 src/dataset/Nazario.csv                      src/dataset/SpamAssasin.csv
 (real phishing emails)                       (real ham + spam emails)
          │                                              │
          ▼                                              │
 ┌──────────────────────────────┐                        │
 │ generate_seqgan_emails.py    │                        │
 │  1. load + clean emails      │                        │
 │  2. split train / test       │                        │
 │  3. build vocabulary         │                        │
 │  4. pretrain generator (MLE) │                        │
 │  5. adversarial training     │                        │
 │  6. sample + filter + format │                        │
 └──────────────┬───────────────┘                        │
                ▼                                        │
 src/dataset/seqgan_generated_phishing.csv               │
 (columns: body, label=phishing, source=SeqGAN)          │
                │                                        │
                ▼                                        ▼
 ┌─────────────────────────────────────────────────────────────────┐
 │ seqgan_experiment.py                                            │
 │  1. pick phishing ratio(s): 0.01 0.05 0.10 0.30 0.50            │
 │  2. load real data (+ ham from --ham-data if phishing-only)     │
 │  3. load synthetic data                                         │
 │  4. for each seed: split real data into train / val / test      │
 │  5. for each ratio and design (TRTR, TSTR, AUGMENTATION):       │
 │       build training set → train 4 classifiers → evaluate       │
 │  6. save per-seed results and mean/std summary                  │
 └──────────────────────────────┬──────────────────────────────────┘
                                ▼
 results/spamassassin_experiments/
   experiment_results_by_seed.csv
   experiment_summary_mean_std.csv
```

### Quick start

```bash
# 1. Generate synthetic phishing emails (needs PyTorch)
python generate_seqgan_emails.py

# 2a. Experiment on a two-class dataset (ham + spam)
python seqgan_experiment.py \
  --data src/dataset/SpamAssasin.csv \
  --synthetic src/dataset/seqgan_generated_phishing.csv \
  --phishing-ratio 0.05

# 2b. Experiment on phishing-only Nazario data; ham comes from SpamAssassin
python seqgan_experiment.py \
  --data src/dataset/Nazario.csv \
  --ham-data src/dataset/SpamAssasin.csv \
  --synthetic src/dataset/seqgan_generated_phishing.csv \
  --phishing-ratio 0.05
```

---

## 2. Datasets

| File | Content | Columns used | Labels |
|------|---------|--------------|--------|
| `src/dataset/Nazario.csv` | Real phishing emails only | `body`, `label` | all `1` (phishing) |
| `src/dataset/SpamAssasin.csv` | Real legitimate (ham) and spam emails | `body`, `label` | `0` ham, `1` spam |
| `src/dataset/seqgan_generated_phishing.csv` | Output of the generator | `body`, `label`, `source` | `phishing` |

Label convention used everywhere: **1 = phishing/spam, 0 = legitimate/ham**.
Text labels such as `spam`, `phishing`, `junk` become 1 and `ham`,
`legitimate`, `normal` become 0.

---

## 3. Flow 1 – `generate_seqgan_emails.py`

### 3.1 What SeqGAN is (in short)

SeqGAN is a GAN for text. It has two neural networks:

- **Generator** – an LSTM language model. It writes an email one token
  (word or punctuation mark) at a time, always predicting the next token from
  the ones it has already written.
- **Discriminator** – a bidirectional GRU classifier. It reads a whole token
  sequence and outputs the probability that it is a *real* email rather than
  one written by the generator.

Text is made of discrete tokens, so the discriminator's gradient cannot flow
back into the generator directly. SeqGAN treats the generator as a
reinforcement-learning *policy*: the discriminator's score is used as a
*reward*, and the generator is updated with a policy gradient so that it
writes emails the discriminator believes are real.

### 3.2 Step by step

#### Step 1 – Load and clean the data (`load_data`, `clean_email`)

1. Read the CSV given by `--data` (default `src/dataset/Nazario.csv`).
2. Find the text column (`body`) and label column (`label`), or use
   `--text-col` / `--label-col`.
3. Normalize labels to 0/1 (`normalize_label`); rows with unknown labels are
   dropped.
4. Clean every email body (`clean_email`):
   - decode HTML entities and remove HTML tags, `<script>` and `<style>`;
   - remove mail header lines (`Received:`, `From:`, `X-Mailer:` ...);
   - remove MIME noise (`content-type`, `charset=`, `boundary=`, `nextpart`);
   - replace links with `URL` and email addresses with `EMAIL` so that no
     real address or link is learned;
   - collapse whitespace and lowercase everything.
5. Drop mailbox system notices ("internal format of your mail folder") and
   emails shorter than `--min-doc-tokens` (default 8) tokens.
6. Stop with an error if no phishing (label 1) rows remain.

#### Step 2 – Split before training (`train_test_split`)

The data is split into a training part and a held-out part
(`--test-size`, default 0.2, seed `--seed`, default 42). Only **phishing
emails from the training part** are used to train SeqGAN. Two-class files are
split stratified by label; phishing-only files such as Nazario cannot be
stratified and are split randomly. At least 20 training phishing emails are
required.

#### Step 3 – Build the vocabulary (`tokenize`, `build_vocab`)

- `tokenize` splits text into words, numbers and punctuation
  (`"verify your account!"` → `verify`, `your`, `account`, `!`).
- `build_vocab` keeps the `--max-vocab` (default 4000) most frequent tokens
  plus four special tokens:
  - `<PAD>` – fills sequences up to a fixed length;
  - `<BOS>` – beginning of sequence;
  - `<EOS>` – end of sequence;
  - `<UNK>` – any word outside the vocabulary.

#### Step 4 – Build training sequences (`make_training_sequences`, `encode`)

Instead of using only the first tokens of every email, the script creates a
**window starting at every sentence boundary** (after `.`, `!` or `?`). Each
window is up to `--max-len` (default 60) tokens and is encoded as
`<BOS> token ids ... <EOS> <PAD> <PAD> ...`.

Why: when only the beginning of each email was used, almost every sequence
started with "dear sir", and the model learned to repeat that opening.
Sentence-start windows give it many more varied beginnings.

#### Step 5 – Stage 1: supervised pretraining (`pretrain_generator`)

The generator is trained as an ordinary language model (maximum likelihood):
given tokens `0..t`, predict token `t+1`, using cross-entropy loss and Adam
(`--pretrain-lr`, default 0.003) for `--pretrain-epochs` (default 8) epochs.
Padding positions are ignored in the loss. This stage teaches the generator
grammar and typical phishing wording. Most of the output quality comes from
here.

#### Step 6 – Stage 2: adversarial training (`adversarial_train`)

For each adversarial epoch (`--adversarial-epochs`, default 1):

1. **Sample** a batch of emails from the generator (`Generator.sample`).
2. **Reward each token** with Monte Carlo rollouts (`rollout_reward`): for
   every prefix of a sampled email, the generator completes the rest of the
   email `--rollouts` times (default 2); the discriminator scores each
   completion and the average probability of "real" is the reward for the
   token at that position.
3. **Policy-gradient update**: tokens that led to "real-looking" emails get
   their probability increased, the others decreased. The average reward is
   subtracted as a *baseline* to make training more stable.
4. **Supervised (MLE) step on real text** is added to the loss with weight
   `--mle-weight` (default 1.0). This keeps the generator close to real
   language and prevents *mode collapse* (generating the same phrase again
   and again).
5. Steps 1–4 repeat up to `--adversarial-steps` times (default 20; `0` means
   a full pass over the data).
6. **Train the discriminator** (`train_discriminator`) on real sequences
   (label 1) versus freshly generated sequences (label 0) for
   `--discriminator-epochs` epochs (default 2).

Use `--adversarial-epochs 0` to skip this stage (faster, pretrained model
only), or `--adversarial-steps 5` for a shorter run.

#### Step 7 – Generate, filter and format (`sample`, `decode`, `format_email`)

The generator writes emails in batches until `--num-generate` (default 1000)
emails have been accepted, or `--num-generate × --max-attempts-factor`
attempts have been made.

During sampling (`Generator.sample`):

- `<PAD>`, `<BOS>` and `<UNK>` can never be chosen (no `<UNK> <UNK> ...`);
- `--generation-temperature` (default 0.8) – lower is safer and more
  repetitive, higher is more varied and less coherent;
- `--top-k` (default 40) – choose only among the 40 most likely tokens;
- `--no-repeat-ngram` (default 3) – never repeat a three-token sequence.

Every decoded email is then checked; it is **rejected** if:

- it has fewer than `--min-tokens` (default 12) tokens;
- it contains the same word twice in a row or a repeated word trigram
  (`has_repeated_words`);
- it is an exact copy of a training email or of an email already generated.

Accepted emails are formatted (`format_email`): sentences start with a
capital letter, `i` becomes `I`, `e - mail` becomes `e-mail`, and the `URL` /
`EMAIL` placeholders are shown as `[link]` / `[email]`.

#### Step 8 – Save the output

The CSV (default `src/dataset/seqgan_generated_phishing.csv`) has:

| Column | Value |
|--------|-------|
| `body` | the synthetic email text |
| `label` | `phishing` |
| `source` | `SeqGAN` |

Beside the CSV, the generator writes `<output stem>_training.json` with the
training hyperparameters, per-epoch losses and timings, plus
`<output stem>_loss_curve.png` when matplotlib is available. The metadata
records pretraining, adversarial and discriminator epoch counts, batch size,
learning rates, rollouts, and training/generation/total durations.

### 3.3 Most useful options

| Option | Default | Effect |
|--------|---------|--------|
| `--data` | `src/dataset/Nazario.csv` | training dataset |
| `--output` | `src/dataset/seqgan_generated_phishing.csv` | output CSV |
| `--num-generate` | 1000 | number of emails to write |
| `--max-len` | 60 | maximum tokens per email |
| `--pretrain-epochs` | 8 | supervised training length |
| `--adversarial-epochs` / `--adversarial-steps` | 1 / 20 | adversarial training length |
| `--generation-temperature` | 0.8 | creativity of the output |
| `--top-k` | 40 | sampling cutoff |
| `--no-repeat-ngram` | 3 | blocks repeated phrases |
| `--device` | `cpu` | use `cuda` if a GPU is available |
| `--seed` | 42 | reproducibility |

---

## 4. Flow 2 – `seqgan_experiment.py`

### 4.1 The question it answers

"If a classifier is trained with synthetic phishing emails, how well does it
detect **real** phishing?" It compares three training designs:

| Design | Training phishing | Training ham | Question answered |
|--------|-------------------|--------------|-------------------|
| **TRTR** – Train Real, Test Real | real | real | Baseline: how good is real data alone? |
| **TSTR** – Train Synthetic, Test Real | synthetic only | real | Can synthetic phishing replace real phishing? |
| **AUGMENTATION** | real + synthetic | real | Does adding synthetic phishing help? |

TSTR and AUGMENTATION run only when `--synthetic` is given. All designs are
**tested on the same real held-out emails**; synthetic emails are never used
for validation or testing.

### 4.2 Step by step

#### Step 1 – Choose phishing ratio(s) (`parse_ratios`, `prompt_ratios`)

The phishing ratio is the share of phishing emails in the **training set**:
`phishing / (phishing + ham)`. Allowed values: `0.01`, `0.05`, `0.10`,
`0.30`, `0.50`. They simulate settings from very rare phishing (1%) to a
balanced set (50%).

- `--phishing-ratio 0.05` – one ratio;
- `--phishing-ratio 0.01,0.10,0.50` – several;
- `--phishing-ratio all` – all five;
- option omitted – you are asked in the terminal; in a non-interactive run
  all ratios are used.

#### Step 2 – Load the real data (`load_email_csv`, `clean_text`)

1. Read `--data`; auto-detect the text column (`text`, `body`, `email` ...)
   and label column (`label`, `class` ...), or use `--text-col` /
   `--label-col`.
2. Normalize labels to 0/1, drop empty texts and duplicates.
3. Clean text (`clean_text`): lowercase, remove HTML tags, replace links with
   `URL` and addresses with `EMAIL`. The same cleaning is applied to real and
   synthetic emails, so most formatting differences between them are removed
   (see the `[link]` caution in section 5).

#### Step 3 – Add ham to phishing-only data (`add_ham_emails`)

A classifier needs both classes. If `--data` contains no ham (for example
Nazario), legitimate emails are taken from `--ham-data` (default
`src/dataset/SpamAssasin.csv`). Only its label-0 rows are added, so its spam
is ignored. Use `--ham-label-col` / `--ham-text-col` if its columns are not
detected. If `--data` already contains both classes, `--ham-data` is not
used. If there are still not two classes, the script stops with an error.

#### Step 4 – Load the synthetic data

`--synthetic` is read the same way. If `--synthetic-label-col` is not given,
every row is treated as phishing (label 1). The text column is auto-detected
(`body` in the generator's output), or set with `--synthetic-text-col`.

#### Step 5 – Split the real data for each seed

For every seed in `--seeds` (default `42,123,2024,2025,2026`):

```
 real data
   ├── 20% → TEST        (real only, natural class distribution, never touched during training)
   └── 80% → train/val pool
              ├── 20% → VALIDATION (real only, used to pick the decision threshold)
              └── 80% → TRAIN      (real; resampled to the chosen ratio below)
```

Overall this is 64% train, 16% validation and 20% test (`--test-size` and
`--validation-size` change the fractions). Both splits are stratified by
label. Running several seeds and reporting the
mean and standard deviation shows how stable the results are.

#### Step 6 – Build the training set for each ratio and design (`make_training_data`, `subsample_to_ratio`)

First, the real training split is resampled to the chosen ratio
(`subsample_to_ratio`):

- all real ham is kept and `round(ratio / (1 - ratio) × ham)` real phishing
  emails are sampled;
- if there are not enough phishing emails, all of them are kept and ham is
  downsampled instead;
- there is always at least one phishing email.

Example: 2000 ham at ratio 0.05 → `0.05 / 0.95 × 2000 ≈ 105` phishing emails.

Then each design builds its training set from that sample:

- **TRTR** – the real sample as is.
- **TSTR** – the real phishing is replaced by the same number of synthetic
  phishing emails; the ham stays the same. If there are not enough synthetic
  emails, a warning is printed and ham is reduced to keep the ratio.
- **AUGMENTATION** – the real sample plus synthetic phishing until phishing
  equals ham (50%). If there are not enough synthetic emails, all available
  ones are used and a warning is printed.

Finally the text is cleaned, duplicates are removed and the rows are
shuffled. The script prints the realized ratio and the number of synthetic
emails for every run.

Example with 2000 ham at ratio 0.05:

| Design | Phishing | Ham | Phishing ratio in training |
|--------|----------|-----|------------------------|
| TRTR | 105 real | 2000 | 0.05 |
| TSTR | 105 synthetic | 2000 | 0.05 |
| AUGMENTATION | 105 real + 1895 synthetic | 2000 | 0.50 |

#### Step 7 – Train the classifiers (`build_models`)

Every training set is used to train four models. Each is a pipeline of a
**TF-IDF vectorizer** (words and word pairs, English stop words removed, up
to `--max-features` features, default 5000) followed by a classifier:

| Model | Notes |
|-------|-------|
| `LogisticRegression` | class-weight balanced |
| `LinearSVM` | class-weight balanced |
| `RandomForest` | 200 trees, class-weight balanced |
| `MultinomialNB` | Naive Bayes, `alpha=0.5` |

#### Step 8 – Evaluate (`evaluate_one`, `choose_f1_threshold`)

1. Score the **validation** emails and choose the decision threshold that
   gives the best F1 score. The test set is never used for this.
2. Score the **test** emails, apply that threshold and compute:
   - **precision** – of the emails flagged as phishing, how many really are;
   - **recall** – of the real phishing emails, how many were caught;
   - **F1** – the balance of precision and recall;
   - **AUPRC** – area under the precision-recall curve, independent of the
     threshold and suited to imbalanced data;
   - the confusion matrix counts `tn`, `fp`, `fn`, `tp`.

#### Step 9 – Save the results

In `--output-dir` (default `results/spamassassin_experiments`):

- `experiment_results_by_seed.csv` – one row per seed × ratio × design ×
  model, with `phishing_ratio` (requested), `train_phishing_ratio`
  (realized), `train_synthetic`, train/validation/test sizes, threshold,
  classifier `fit_seconds`, metrics and confusion matrix counts;
- `experiment_summary_mean_std.csv` – mean and standard deviation of
  precision, recall, F1 and AUPRC across seeds, grouped by ratio, design and
  model. The same summary is printed at the end.
- `seqgan_training_numbers.json` – the loaded generator metadata together
  with total experiment time and summed classifier fit time.
- `seqgan_loss_curve.png` – a figure of the generator's recorded training
  losses, if its metadata exists and matplotlib is available.

At the end, the `===== NUMBERS =====` block prints the SeqGAN epoch counts,
batch size, learning rates, rollouts, SeqGAN training time, experiment elapsed
time and summed classifier fit time. Metadata beside the synthetic CSV is
loaded automatically; use `--seqgan-metadata` to provide another path. Older
synthetic CSVs without metadata still get experiment timings, but cannot provide
SeqGAN hyperparameters or a loss curve.

### 4.3 How to read the results

- **TSTR close to TRTR** – the synthetic emails capture the important
  features of real phishing.
- **TSTR much lower than TRTR** – the synthetic emails differ from real
  phishing (for example, less fluent or less varied).
- **AUGMENTATION above TRTR**, especially at low ratios (0.01, 0.05) – the
  synthetic emails help when real phishing examples are rare. This is the
  main expected benefit.
- Compare **AUPRC** first; it does not depend on the threshold.
- Look at the standard deviation: small differences inside one standard
  deviation are not meaningful.

---

## 5. Important cautions

- **Data leakage.** The generator splits its own dataset once (seed 42).
  The experiment makes new splits for every seed and, when Nazario is the
  real data, combines it with SpamAssassin ham first. Synthetic emails can
  therefore be learned from phishing emails that end up in the experiment's
  test set, which can make TSTR and AUGMENTATION look better than they are.
  For a strict result, generate a separate synthetic file per seed from that
  seed's training phishing only, or use a different phishing source for the
  generator than for the experiment's `--data`.
- **Spam is not phishing.** With `--data src/dataset/SpamAssasin.csv`, the
  positive class is spam; synthetic phishing from Nazario is then added as
  that positive class.
- **Placeholder mismatch.** Generated emails show links and addresses as
  `[link]` / `[email]`, while real emails get `URL` / `EMAIL` from
  `clean_text`. A classifier can learn this difference instead of real
  phishing features; check for it when TSTR or AUGMENTATION results look
  unexpectedly good or bad.
- **Synthetic quality.** Some generated emails are still incoherent or copy
  phone numbers, brands or addresses from the training data. Review a sample
  before using them.
- **Run time.** Generator training with the defaults can take about 20
  minutes on a CPU. The experiment trains 4 models × designs × ratios × seeds;
  start with one seed and one ratio (`--seeds 42 --phishing-ratio 0.05`).
- Keep the generated emails for research and classifier training only; never
  send them.

---

## 6. Function reference

### `generate_seqgan_emails.py`

| Function / class | Purpose |
|------------------|---------|
| `clean_email` | removes HTML, headers, MIME noise; masks links and addresses |
| `tokenize` | splits text into words, numbers and punctuation |
| `load_data` | reads the CSV, normalizes labels, cleans and filters emails |
| `build_vocab` / `encode` / `decode` | text ↔ token ids |
| `make_training_sequences` | sentence-start training windows |
| `Generator` | LSTM language model; `sample` writes emails |
| `Discriminator` | bidirectional GRU real/fake classifier |
| `pretrain_generator` | Stage 1, supervised training |
| `train_discriminator` | trains the discriminator on real vs generated |
| `rollout_reward` | Monte Carlo per-token rewards |
| `adversarial_train` | Stage 2, policy gradient + MLE |
| `has_repeated_words` | rejects degenerate repetitive output |
| `format_email` | capitalization and placeholder formatting |

### `seqgan_experiment.py`

| Function | Purpose |
|----------|---------|
| `parse_ratios` / `prompt_ratios` | ratio selection |
| `load_email_csv` / `find_column` / `normalize_label` | load any email CSV |
| `add_ham_emails` | adds ham to phishing-only data |
| `clean_text` | shared cleaning for real and synthetic text |
| `subsample_to_ratio` | resamples training data to the chosen ratio |
| `make_training_data` | builds TRTR / TSTR / AUGMENTATION training sets |
| `build_models` | four TF-IDF classifier pipelines |
| `choose_f1_threshold` | best-F1 threshold on validation data |
| `evaluate_one` | test metrics and confusion matrix |
