## Run 

**TRTR**: Train on real emails and test on real emails.
**TSTR**: Train on synthetic phishing emails and real legitimate emails, then test on real emails.
**Data augmentation**: Combine real and synthetic phishing emails for training, then test on real

## Classifiers used 
```
Logistic Regression
Linear SVM
Random Forest
Multinomial Naive Bayes
```
## Project setup

### Libraries required
`pip install pandas numpy scikit-learn scipy`

For a step-by-step explanation of the whole pipeline, from generating emails to
the experiment results, see `README_SEQGAN_FLOW.md`.

### Generate emails
Install PyTorch as well, then run `python generate_seqgan_emails.py`. The
generator writes `src/dataset/seqgan_generated_phishing.csv` by default, with
the email content in `body` and the class in `label`.
It also writes `seqgan_generated_phishing_training.json` with the selected
epochs, batch size, learning rates, rollouts, elapsed training times and losses,
plus `seqgan_generated_phishing_loss_curve.png` when matplotlib is available.
The default training data is `src/dataset/Nazario.csv` (phishing-only, cleaner
bodies). Two-class files such as `--data src/dataset/SpamAssasin.csv` still work;
only the label-1 rows in the training split are used.

To use the generated emails in a controlled-ratio classifier experiment, for
example at a 5% phishing ratio:
```bash
python generate_seqgan_emails.py
python seqgan_experiment.py \
  --data src/dataset/SpamAssasin.csv \
  --synthetic src/dataset/seqgan_generated_phishing.csv \
  --label-col label --text-col body --phishing-ratio 0.05
```

What the generator does to produce readable output:
- strips mail header lines, MIME/charset junk and mailbox "internal format" records;
- trains on windows starting at every sentence boundary (not only the first
  tokens of each email), which prevents collapse onto one opening like "dear sir";
- adversarial training uses a reward baseline plus an interleaved supervised
  step (`--mle-weight 1.0`), capped at `--adversarial-steps 20` per epoch;
- samples with `--generation-temperature 0.8`, `--top-k 40`, `--no-repeat-ngram 3`
  and rejects samples with adjacent duplicate words or a repeated word trigram;
- formats output: sentence capitalization, `e-mail` rejoined, and redacted
  links/addresses shown as `[link]` / `[email]`.

Seed-42 CPU run with defaults (200 samples, about 20 minutes on 16 cores, most of
it adversarial rollouts): 0 samples start with "dear sir", 1 of 200 has a repeated
trigram, 64% have a unique first three words, mean length 40 tokens. Use
`--adversarial-steps 5` or `--adversarial-epochs 0` for faster runs.

Limitations: samples are usually readable but some contain broken fragments, and
the model sometimes copies specific phone numbers, brands or addresses from the
training emails. Only exact duplicates of training emails are filtered out.
Review samples before use, and keep the generated data separate from the real
held-out test set.

### Controlled phishing-ratio experiments
`seqgan_experiment.py` supports training phishing ratios of `0.01`, `0.05`,
`0.10`, `0.30`, and `0.50`. The ratio is the share of phishing examples among
phishing and ham examples in the training data only; validation and held-out
test sets retain their natural class distributions.

When the real dataset is phishing-only, such as Nazario, the experiment adds
label-0 legitimate emails from `src/dataset/SpamAssasin.csv` by default. You
can select another source with `--ham-data`, and provide `--ham-label-col` or
`--ham-text-col` if its columns are not auto-detected. Datasets that already
contain both classes are used as before; the ham source is ignored.

Select one ratio or a comma-separated subset:
```bash
python seqgan_experiment.py --data src/dataset/SpamAssasin.csv --phishing-ratio 0.05
python seqgan_experiment.py --data src/dataset/SpamAssasin.csv --phishing-ratio 0.01,0.10,0.50
python seqgan_experiment.py --data src/dataset/Nazario.csv --ham-data src/dataset/SpamAssasin.csv --phishing-ratio 0.05
```

Use `--phishing-ratio all` to run all five ratios. If the option is omitted,
interactive terminals prompt for a selection and non-interactive runs process
all ratios. TRTR samples the real training partition to the selected ratio;
TSTR uses synthetic phishing examples and adjusts the real ham count if the
synthetic pool is too small; augmentation starts with real phishing at the
selected ratio and adds synthetic phishing up to a 50% training share. If the
synthetic pool is insufficient for augmentation, the run warns and uses the
available samples. Results include requested `phishing_ratio`, realized
`train_phishing_ratio`, and `train_synthetic` counts, and summaries are grouped
by ratio, design, and classifier.
Each per-seed result row also records classifier `fit_seconds`. The final
`===== NUMBERS =====` block reports SeqGAN epochs, batch size, learning rates,
rollouts, SeqGAN and experiment elapsed times, and summed classifier fit time.
The experiment auto-loads the metadata beside `--synthetic`; override that path
with `--seqgan-metadata` if needed. If the file is absent, only SeqGAN's numbers
and loss curve are unavailable.

### Run TRTR
`python seqgan_experiment.py --data src/dataset/SpamAssasin.csv`
### Run TSTR
`We need a CSV containing synthetic phishing emails generated by our SeqGAN model.`
```
python seqgan_experiment.py \
    --data src/dataset/SpamAssasin.csv \
    --synthetic results/seqgan_generated_dataset.csv \
    --label-col label \
    --text-col body
```


<b>Important:</b> For a valid experiment, SeqGAN must be trained only on the real phishing emails in the corresponding training partition. Do not generate synthetic emails using the complete dataset before separating the test set. The script uses the same synthetic CSV across seeds, so this is suitable for an initial experiment, but for strict five-seed evaluation, generate separate synthetic datasets from each seed's training partition.

**The script creates:**

```
results/
└── spamassassin_experiments/
    ├── experiment_results_by_seed.csv
    ├── experiment_summary_mean_std.csv
    ├── seqgan_training_numbers.json
    └── seqgan_loss_curve.png  (when metadata and matplotlib are available)
```