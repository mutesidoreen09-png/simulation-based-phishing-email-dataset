#!/usr/bin/env python3
"""
Run TRTR, TSTR, and data-augmentation phishing/spam classification experiments.

Expected inputs:
  1) Real dataset: CSV containing a binary label column and an email-text column.
  2) Optional SeqGAN output CSV: synthetic phishing emails generated ONLY from the
     real training partition for the corresponding seed. See leakage note below.

Examples:
  python seqgan_experiment.py \
      --data src/dataset/Nazario.csv \
      --ham-data src/dataset/SpamAssasin.csv \
      --label-col label --text-col text

  python seqgan_experiment.py \
      --data src/dataset/Nazario.csv \
      --synthetic src/dataset/seqgan_generated_phishing.csv \
      --label-col label --text-col text

Label convention:
  Numeric 1 = spam/phishing, 0 = ham/legitimate.
  Text labels such as spam/phishing/junk = positive; ham/legitimate/normal = negative.

Important:
  A synthetic CSV generated once from the FULL real dataset can leak information
  from the held-out test set. For a strict experiment, train SeqGAN separately
  on each seed's REAL TRAINING phishing partition, then generate that seed's
  synthetic phishing CSV and pass it using --synthetic. Do not train SeqGAN on
  validation or test messages.
"""

import argparse
import json
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from seqgan_training_metrics import plot_loss_curves, training_metadata_path


POSITIVE = {
    "1", "spam", "phishing", "phish", "junk", "malicious", "positive"
}
NEGATIVE = {
    "0", "ham", "legitimate", "legit", "normal", "benign", "non-spam",
    "nonspam", "negative"
}
PHISHING_RATIOS = (0.01, 0.05, 0.10, 0.30, 0.50)


def resolve_seqgan_metadata_path(synthetic_path=None, metadata_path=None):
    if metadata_path:
        return Path(metadata_path)
    if synthetic_path:
        return training_metadata_path(synthetic_path)
    return None


def load_seqgan_metadata(synthetic_path=None, metadata_path=None):
    """Load explicit or synthetic-CSV-adjacent SeqGAN metadata, if present."""
    path = resolve_seqgan_metadata_path(synthetic_path, metadata_path)
    if path is None or not path.is_file():
        return None
    try:
        with path.open(encoding="utf-8") as metadata_file:
            metadata = json.load(metadata_file)
    except (OSError, json.JSONDecodeError) as exc:
        warnings.warn(f"Could not read SeqGAN metadata from {path}: {exc}")
        return None
    if not isinstance(metadata, dict):
        warnings.warn(f"SeqGAN metadata at {path} is not a JSON object.")
        return None
    return metadata


def format_numbers_report(metadata, experiment_seconds, classifier_fit_seconds, fit_count):
    lines = ["===== NUMBERS ====="]
    if metadata:
        hyperparameters = metadata.get("hyperparameters", {})
        timings = metadata.get("timings_seconds", {})
        epochs = (
            hyperparameters.get("pretrain_epochs", "unknown"),
            hyperparameters.get("adversarial_epochs", "unknown"),
            hyperparameters.get("discriminator_epochs", "unknown"),
        )
        lines.extend([
            "SeqGAN epochs run (pretrain/adversarial/discriminator): "
            f"{epochs[0]}/{epochs[1]}/"
            f"{hyperparameters.get('discriminator_epochs_run', epochs[2])}",
            f"SeqGAN batch size: {hyperparameters.get('batch_size', 'unknown')}",
            "SeqGAN learning rates (pretrain/generator/discriminator): "
            f"{hyperparameters.get('pretrain_lr', 'unknown')}/"
            f"{hyperparameters.get('generator_lr', 'unknown')}/"
            f"{hyperparameters.get('discriminator_lr', 'unknown')}",
            f"SeqGAN rollouts: {hyperparameters.get('rollouts', 'unknown')}",
            "SeqGAN training time: "
            f"{timings.get('seqgan_training', 'unknown')} seconds",
        ])
    else:
        lines.append(
            "SeqGAN generator numbers unavailable (metadata file not found or unreadable)."
        )
    lines.extend([
        f"Experiment elapsed time: {experiment_seconds:.2f} seconds",
        "Classifier fit time (sum of model fits): "
        f"{classifier_fit_seconds:.2f} seconds across {fit_count} fits",
    ])
    return "\n".join(lines)


def parse_ratios(value):
    """Parse one or more requested phishing ratios, or the special value all."""
    value = str(value).strip().lower()
    if value == "all":
        return list(PHISHING_RATIOS)

    selected = []
    for part in value.split(","):
        try:
            requested = float(part.strip())
        except ValueError as exc:
            raise ValueError(f"Invalid phishing ratio {part!r}.") from exc
        ratio = next(
            (allowed for allowed in PHISHING_RATIOS
             if np.isclose(requested, allowed, rtol=0, atol=1e-8)),
            None,
        )
        if ratio is None:
            choices = ", ".join(f"{allowed:.2f}" for allowed in PHISHING_RATIOS)
            raise ValueError(
                f"Unsupported phishing ratio {requested:g}; choose from {choices}, or 'all'."
            )
        if ratio not in selected:
            selected.append(ratio)
    if not selected:
        raise ValueError("Select at least one phishing ratio or use 'all'.")
    return selected


def prompt_ratios():
    choices = ", ".join(f"{ratio:.2f}" for ratio in PHISHING_RATIOS)
    print(f"Available training phishing ratios: {choices}")
    value = input("Choose one or more comma-separated ratios, or 'all' [all]: ").strip()
    return parse_ratios(value or "all")


def normalize_label(value):
    """Convert common spam/phishing labels to 1 and ham/legitimate to 0."""
    if pd.isna(value):
        return np.nan
    s = str(value).strip().lower()
    if s in POSITIVE:
        return 1
    if s in NEGATIVE:
        return 0
    # Handle labels such as "spam email" or "legitimate email".
    if any(word in s for word in ("phish", "spam", "malicious", "junk")):
        return 1
    if any(word in s for word in ("legitimate", "legit", "ham", "benign", "normal")):
        return 0
    raise ValueError(
        f"Cannot interpret label value {value!r}. "
        "Use 1 for spam/phishing and 0 for ham/legitimate, "
        "or provide recognizable text labels."
    )


def find_column(df, requested, candidates, kind):
    if requested:
        if requested not in df.columns:
            raise ValueError(
                f"{kind} column {requested!r} not found. "
                f"Available columns: {list(df.columns)}"
            )
        return requested

    lower_to_original = {str(c).strip().lower(): c for c in df.columns}
    for candidate in candidates:
        if candidate in lower_to_original:
            return lower_to_original[candidate]

    raise ValueError(
        f"Could not automatically identify the {kind} column. "
        f"Available columns: {list(df.columns)}. "
        f"Pass it explicitly with --{kind}-col."
    )


def load_email_csv(path, label_col=None, text_col=None, synthetic=False):
    df = pd.read_csv(path, encoding="utf-8", on_bad_lines="skip")
    if df.empty:
        raise ValueError(f"No rows found in {path}")

    text_col = find_column(
        df, text_col,
        ["text", "body", "email", "message", "content", "v2", "mail"],
        "text"
    )

    if synthetic and label_col is None:
        labels = pd.Series(np.ones(len(df), dtype=int), index=df.index)
    else:
        label_col = find_column(
            df, label_col,
            ["label", "class", "category", "target", "v1", "type", "is_spam"],
            "label"
        )
        labels = df[label_col].map(normalize_label)

    out = pd.DataFrame({
        "text": df[text_col].fillna("").astype(str).str.strip(),
        "label": labels
    })
    out = out.dropna(subset=["label"])
    out = out[out["text"].str.len() > 0]
    out["label"] = out["label"].astype(int)
    out = out.drop_duplicates(subset=["text", "label"]).reset_index(drop=True)

    if synthetic:
        # Synthetic input is intended to contain generated phishing/spam only.
        out = out[out["label"] == 1].copy()
        out["label"] = 1

    return out


def add_ham_emails(real, ham):
    """Add only legitimate emails from another dataset to real data."""
    ham = ham[ham["label"] == 0]
    return pd.concat([real, ham], ignore_index=True).drop_duplicates(
        subset=["text", "label"]
    ).reset_index(drop=True)


def clean_text(text):
    """Lightweight identical cleaning for real and synthetic email bodies."""
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)       # remove HTML tags
    text = re.sub(r"https?://\S+|www\.\S+", " URL ", text)
    text = re.sub(r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b", " EMAIL ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_models(seed, max_features):
    # All models use the same TF-IDF preprocessing pipeline.
    common = dict(
        lowercase=False,
        max_features=max_features,
        stop_words="english",
        min_df=2,
        max_df=0.95,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )

    models = {
        "LogisticRegression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=seed
        ),
        "LinearSVM": LinearSVC(
            class_weight="balanced", random_state=seed
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced",
            random_state=seed, n_jobs=-1
        ),
        "MultinomialNB": MultinomialNB(alpha=0.5),
    }

    pipelines = {}
    for name, estimator in models.items():
        pipelines[name] = Pipeline([
            ("tfidf", TfidfVectorizer(**common)),
            ("classifier", estimator),
        ])
    return pipelines


def get_scores(model, texts):
    clf = model.named_steps["classifier"]
    if hasattr(clf, "predict_proba"):
        return model.predict_proba(texts)[:, 1]
    return model.decision_function(texts)


def choose_f1_threshold(y_true, scores):
    """Choose threshold on validation data only; never on the test set."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    if len(thresholds) == 0:
        return 0.0
    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-12)
    )
    best = int(np.nanargmax(f1_values))
    return float(thresholds[best])


def _sample_rows(frame, count, seed):
    if count <= 0:
        return frame.iloc[:0].copy()
    if count >= len(frame):
        return frame.copy()
    return frame.sample(n=count, random_state=seed)


def subsample_to_ratio(phish_df, ham_df, ratio, seed):
    """Return a labeled sample at the target positive-class ratio when possible."""
    ratio = float(ratio)
    if not 0 < ratio < 1:
        raise ValueError("Phishing ratio must be greater than 0 and less than 1.")
    if phish_df.empty or ham_df.empty:
        raise ValueError("Both phishing and ham training examples are required.")

    target_phish = max(1, round(ratio / (1 - ratio) * len(ham_df)))
    if target_phish <= len(phish_df):
        selected_phish = _sample_rows(phish_df, target_phish, seed)
        selected_ham = ham_df.copy()
    else:
        selected_phish = phish_df.copy()
        target_ham = max(1, round(len(phish_df) * (1 - ratio) / ratio))
        selected_ham = _sample_rows(ham_df, min(target_ham, len(ham_df)), seed)

    return pd.concat([selected_phish, selected_ham], ignore_index=True)


def make_training_data(real_train, synthetic, design, seed, ratio=None):
    real_phish = real_train[real_train.label == 1][["text", "label"]]
    real_ham = real_train[real_train.label == 0][["text", "label"]]

    if ratio is None:
        if design == "TRTR":
            train = real_train[["text", "label"]].copy()
            train["_synthetic"] = False
        elif design == "TSTR":
            if synthetic is None or synthetic.empty:
                raise ValueError("TSTR requires --synthetic with generated phishing emails.")
            train = pd.concat([
                synthetic[["text"]].assign(label=1, _synthetic=True),
                real_ham.assign(_synthetic=False),
            ], ignore_index=True)
        elif design == "AUGMENTATION":
            if synthetic is None or synthetic.empty:
                raise ValueError("AUGMENTATION requires --synthetic with generated phishing emails.")
            train = pd.concat([
                real_train[["text", "label"]].assign(_synthetic=False),
                synthetic[["text"]].assign(label=1, _synthetic=True),
            ], ignore_index=True)
        else:
            raise ValueError(f"Unknown design: {design}")
    else:
        real_at_ratio = subsample_to_ratio(real_phish, real_ham, ratio, seed)
        real_at_ratio["_synthetic"] = False

        if design == "TRTR":
            train = real_at_ratio

        elif design == "TSTR":
            if synthetic is None or synthetic.empty:
                raise ValueError("TSTR requires --synthetic with generated phishing emails.")
            target_phish = int((real_at_ratio.label == 1).sum())
            target_ham = int((real_at_ratio.label == 0).sum())
            selected_synthetic = _sample_rows(
                synthetic[["text"]].assign(label=1),
                min(target_phish, len(synthetic)), seed,
            )
            if len(selected_synthetic) < target_phish:
                warnings.warn(
                    f"TSTR requested {target_phish} synthetic phishing emails, "
                    f"but only {len(selected_synthetic)} are available; downsampling ham "
                    "to preserve the selected ratio.",
                    RuntimeWarning,
                )
                target_ham = min(
                    target_ham,
                    max(1, round(len(selected_synthetic) * (1 - ratio) / ratio)),
                )
            selected_ham = _sample_rows(real_ham, target_ham, seed)
            train = pd.concat([
                selected_synthetic.assign(_synthetic=True),
                selected_ham.assign(_synthetic=False),
            ], ignore_index=True)

        elif design == "AUGMENTATION":
            if synthetic is None or synthetic.empty:
                raise ValueError("AUGMENTATION requires --synthetic with generated phishing emails.")
            target_synthetic = max(
                0,
                int((real_at_ratio.label == 0).sum())
                - int((real_at_ratio.label == 1).sum()),
            )
            selected_synthetic = _sample_rows(
                synthetic[["text"]].assign(label=1),
                min(target_synthetic, len(synthetic)), seed,
            )
            if len(selected_synthetic) < target_synthetic:
                warnings.warn(
                    f"Augmentation needs {target_synthetic} synthetic phishing emails "
                    f"to reach 50%, but only {len(selected_synthetic)} are available; "
                    "using all available synthetic emails.",
                    RuntimeWarning,
                )
            train = pd.concat([
                real_at_ratio,
                selected_synthetic.assign(_synthetic=True),
            ], ignore_index=True)

        else:
            raise ValueError(f"Unknown design: {design}")

    train["text"] = train["text"].map(clean_text)
    train = train[train.text.str.len() > 0].drop_duplicates(
        subset=["text", "label"]
    )
    return train.sample(frac=1, random_state=seed).reset_index(drop=True)


def evaluate_one(model, X_val, y_val, X_test, y_test):
    val_scores = get_scores(model, X_val)
    threshold = choose_f1_threshold(y_val, val_scores)

    test_scores = get_scores(model, X_test)
    predictions = (test_scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    return {
        "threshold": threshold,
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "auprc": average_precision_score(y_test, test_scores),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Run TRTR, TSTR, and augmentation experiments."
    )
    parser.add_argument("--data", required=True, help="Original real email CSV.")
    parser.add_argument(
        "--ham-data", default="src/dataset/SpamAssasin.csv",
        help="CSV used to supplement phishing-only real data with legitimate emails.",
    )
    parser.add_argument("--synthetic", default=None,
                        help="Optional SeqGAN-generated phishing-only CSV.")
    parser.add_argument("--label-col", default=None,
                        help="Label column in real CSV (auto-detected if omitted).")
    parser.add_argument("--text-col", default=None,
                        help="Email text column in real CSV (auto-detected if omitted).")
    parser.add_argument("--ham-label-col", default=None,
                        help="Label column in ham CSV (auto-detected if omitted).")
    parser.add_argument("--ham-text-col", default=None,
                        help="Email text column in ham CSV (auto-detected if omitted).")
    parser.add_argument("--synthetic-label-col", default=None,
                        help="Label column in synthetic CSV; omit if it contains only phishing.")
    parser.add_argument("--synthetic-text-col", default=None,
                        help="Text column in synthetic CSV; auto-detected if omitted.")
    parser.add_argument("--seeds", default="42,123,2024,2025,2026")
    parser.add_argument("--max-features", type=int, default=5000)
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--validation-size", type=float, default=0.20,
                        help="Fraction of remaining train/validation pool.")
    parser.add_argument(
        "--phishing-ratio", default=None,
        help="Training phishing ratio: 0.01, 0.05, 0.10, 0.30, 0.50; "
             "comma-separate choices or use 'all'. Defaults to a prompt in a TTY, "
             "otherwise all ratios.",
    )
    parser.add_argument("--output-dir", default="results/experiments")
    parser.add_argument(
        "--seqgan-metadata", default=None,
        help="SeqGAN training JSON; defaults to <synthetic stem>_training.json beside --synthetic.",
    )
    args = parser.parse_args()
    experiment_start = time.perf_counter()

    metadata_path = resolve_seqgan_metadata_path(args.synthetic, args.seqgan_metadata)
    seqgan_metadata = load_seqgan_metadata(args.synthetic, args.seqgan_metadata)

    try:
        if args.phishing_ratio is not None:
            ratios = parse_ratios(args.phishing_ratio)
        elif sys.stdin.isatty():
            ratios = prompt_ratios()
        else:
            ratios = list(PHISHING_RATIOS)
    except ValueError as exc:
        parser.error(str(exc))
    print("Selected training phishing ratios:", ", ".join(f"{ratio:.2f}" for ratio in ratios))

    real = load_email_csv(args.data, args.label_col, args.text_col)
    real["text"] = real["text"].map(clean_text)
    real = real[real.text.str.len() > 0].drop_duplicates(
        subset=["text", "label"]
    ).reset_index(drop=True)

    if 0 not in set(real.label):
        if args.ham_data:
            if not Path(args.ham_data).is_file():
                raise ValueError(
                    f"Ham dataset {args.ham_data!r} was not found. "
                    "Pass an existing CSV with --ham-data."
                )
            ham = load_email_csv(
                args.ham_data, args.ham_label_col, args.ham_text_col
            )
            ham["text"] = ham["text"].map(clean_text)
            ham = ham[ham.text.str.len() > 0].reset_index(drop=True)
            previous_ham_count = int((real.label == 0).sum())
            real = add_ham_emails(real, ham)
            added_ham_count = int((real.label == 0).sum()) - previous_ham_count
            print(f"Added {added_ham_count} legitimate emails from {args.ham_data}")

    if real.label.nunique() != 2:
        raise ValueError(
            "The real dataset must contain both classes (0 and 1). "
            "For phishing-only input, provide a ham dataset with label-0 emails "
            "using --ham-data (and --ham-label-col/--ham-text-col if needed)."
        )

    synthetic = None
    if args.synthetic:
        synthetic = load_email_csv(
            args.synthetic,
            args.synthetic_label_col,
            args.synthetic_text_col or args.text_col,
            synthetic=True,
        )
        synthetic["text"] = synthetic["text"].map(clean_text)
        synthetic = synthetic[synthetic.text.str.len() > 0].reset_index(drop=True)
        if synthetic.empty:
            raise ValueError("No usable synthetic phishing emails found.")

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\nDataset summary")
    print("----------------")
    print(f"Usable real emails: {len(real)}")
    print(f"Real legitimate/ham (0): {(real.label == 0).sum()}")
    print(f"Real phishing/spam (1): {(real.label == 1).sum()}")
    if synthetic is not None:
        print(f"Synthetic phishing emails: {len(synthetic)}")
    print("\nNote: thresholds are selected on validation data only.")

    records = []
    classifier_fit_seconds = 0.0
    classifier_fit_count = 0
    designs = ["TRTR"]
    if synthetic is not None:
        designs += ["TSTR", "AUGMENTATION"]

    for seed in seeds:
        # First reserve a real-only held-out test set.
        train_val, test = train_test_split(
            real, test_size=args.test_size, random_state=seed,
            stratify=real.label
        )

        # Split the remaining real data into train and validation.
        train, validation = train_test_split(
            train_val, test_size=args.validation_size, random_state=seed,
            stratify=train_val.label
        )

        X_val = validation.text.tolist()
        y_val = validation.label.to_numpy()
        X_test = test.text.tolist()
        y_test = test.label.to_numpy()

        print(f"\n===== Seed {seed} =====")
        print(f"Train real: {len(train)} | Validation real: {len(validation)} "
              f"| Test real: {len(test)}")
        print(f"Test class counts: ham={(test.label == 0).sum()}, "
              f"spam={(test.label == 1).sum()}")

        # NOTE: The synthetic file must have been generated using this seed's
        # real TRAIN phishing partition only. A single fixed synthetic file
        # is convenient for an initial pilot, but is not a strict seed-wise
        # leakage-safe SeqGAN evaluation.
        for ratio in ratios:
            print(f"\n--- Selected training phishing ratio: {ratio:.2f} ---")
            for design in designs:
                training_data = make_training_data(
                    train, synthetic, design, seed, ratio=ratio
                )

                if training_data.label.nunique() != 2:
                    print(f"Skipping {design}: training data has only one class.")
                    continue

                X_train = training_data.text.tolist()
                y_train = training_data.label.to_numpy()
                actual_ratio = float((training_data.label == 1).mean())
                synthetic_count = int(training_data["_synthetic"].sum())

                print(f"\n-- {design}: train={len(training_data)}, "
                      f"ham={(training_data.label == 0).sum()}, "
                      f"spam={(training_data.label == 1).sum()}, "
                      f"actual phishing ratio={actual_ratio:.4f}, "
                      f"synthetic={synthetic_count}")

                for model_name, model in build_models(seed, args.max_features).items():
                    try:
                        fit_start = time.perf_counter()
                        try:
                            model.fit(X_train, y_train)
                        finally:
                            fit_seconds = time.perf_counter() - fit_start
                            classifier_fit_seconds += fit_seconds
                            classifier_fit_count += 1
                        metrics = evaluate_one(
                            model, X_val, y_val, X_test, y_test
                        )
                        row = {
                            "seed": seed,
                            "phishing_ratio": ratio,
                            "train_phishing_ratio": actual_ratio,
                            "train_synthetic": synthetic_count,
                            "design": design,
                            "model": model_name,
                            "train_size": len(training_data),
                            "fit_seconds": fit_seconds,
                            "train_ham": int((training_data.label == 0).sum()),
                            "train_spam": int((training_data.label == 1).sum()),
                            "validation_size": len(validation),
                            "test_size": len(test),
                            **metrics,
                        }
                        records.append(row)
                        print(
                            f"{model_name:20s} "
                            f"P={metrics['precision']:.4f} "
                            f"R={metrics['recall']:.4f} "
                            f"F1={metrics['f1']:.4f} "
                            f"AUPRC={metrics['auprc']:.4f} "
                            f"threshold={metrics['threshold']:.4f}"
                        )
                    except Exception as exc:
                        print(f"ERROR {design}/{model_name}: {exc}")

    if not records:
        raise RuntimeError("No experiments completed successfully.")

    results = pd.DataFrame(records)
    raw_path = output_dir / "experiment_results_by_seed.csv"
    results.to_csv(raw_path, index=False)

    metric_cols = ["precision", "recall", "f1", "auprc"]
    summary = (
        results.groupby(["phishing_ratio", "design", "model"])[metric_cols]
        .agg(["mean", "std"])
        .round(4)
    )
    summary_path = output_dir / "experiment_summary_mean_std.csv"
    summary.to_csv(summary_path)

    print("\n===== SUMMARY: mean and standard deviation across seeds =====")
    print(summary)
    print(f"\nDetailed results saved to: {raw_path}")
    print(f"Summary saved to: {summary_path}")
    print("\nUse the held-out real test results for Chapter 4. "
          "Do not select thresholds using test labels.")

    experiment_seconds = time.perf_counter() - experiment_start
    numbers_path = output_dir / "seqgan_training_numbers.json"
    numbers = {
        "seqgan_metadata_path": str(metadata_path) if metadata_path else None,
        "seqgan_training_metadata": seqgan_metadata,
        "experiment": {
            "experiment_seconds": experiment_seconds,
            "classifier_fit_seconds": classifier_fit_seconds,
            "classifier_fit_count": classifier_fit_count,
        },
    }
    numbers_path.write_text(json.dumps(numbers, indent=2), encoding="utf-8")
    loss_curve_path = None
    if seqgan_metadata is not None:
        loss_curve_path = plot_loss_curves(
            seqgan_metadata, output_dir / "seqgan_loss_curve.png"
        )
    elif metadata_path is not None:
        print(f"SeqGAN metadata not found at: {metadata_path}")

    print()
    print(format_numbers_report(
        seqgan_metadata, experiment_seconds, classifier_fit_seconds,
        classifier_fit_count,
    ))
    print(f"Training numbers saved to: {numbers_path}")
    if loss_curve_path:
        print(f"SeqGAN loss curve saved to: {loss_curve_path}")


if __name__ == "__main__":
    main()
