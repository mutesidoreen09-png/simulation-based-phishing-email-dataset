#!/usr/bin/env python3
"""
CPU-friendly SeqGAN-style phishing-email text generator.

Important:
- Trains only on phishing/spam emails from the REAL TRAINING partition.
- Splits the real dataset before training to avoid using held-out test records.
- Generates synthetic phishing text only; it does not generate legitimate emails.
- The output is intended for controlled defensive research and classifier evaluation.

Install:
    pip install pandas numpy scikit-learn torch

Example:
    python generate_seqgan_emails.py \
        --data src/dataset/Nazario.csv \
        --output src/dataset/seqgan_generated_phishing.csv \
        --num-generate 2000 \
        --text-col body --label-col label

Phishing-only datasets (a single label-1 class) and two-class spam/ham datasets
are both supported; only label-1 rows of the training split are used.

If column names are not supplied, the script attempts to detect them.
"""

import argparse
import html
import json
import re
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split

from seqgan_training_metrics import plot_loss_curves, training_metadata_path


PAD, BOS, EOS, UNK = "<PAD>", "<BOS>", "<EOS>", "<UNK>"
SPECIALS = [PAD, BOS, EOS, UNK]

# Mail header field names that may appear at the start of a line in raw bodies.
HEADER_FIELDS = (
    "return-path|received|delivered-to|message-id|in-reply-to|references|"
    "x-[\\w-]+|dkim-signature|authentication-results|content-type|"
    "content-transfer-encoding|content-disposition|content-id|mime-version|"
    "from|to|cc|bcc|reply-to|sender|subject|date|status|importance|precedence|list-[\\w-]+"
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def clean_email(text):
    text = html.unescape(str(text))
    text = text.replace("\xa0", " ").replace("\u200b", " ").replace("\u00ad", "")
    text = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", text)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    # Drop whole mail header lines such as "Received: ..." or "X-Mailer: ...".
    text = re.sub(rf"(?im)^\s*(?:{HEADER_FIELDS})\s*:.*$", " ", text)
    text = re.sub(r"(?i)\b(?:content-type|content-transfer-encoding|mime-version):\s*[\w./+-]+", " ", text)
    text = re.sub(r"(?i)\bnextpart[\w.-]*", " ", text)
    text = re.sub(r"(?i)\b(?:charset|boundary)\s*=\s*\"?[\w.\-/]+\"?", " ", text)
    text = re.sub(r"[-=_]{3,}", " ", text)
    text = re.sub(r"(?i)https?://\S+|www\.\S+", " URL ", text)
    text = re.sub(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", " EMAIL ", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def tokenize(text):
    # Keep words, numbers and common punctuation as discrete tokens.
    return re.findall(r"[a-z]+(?:'[a-z]+)?|\d+|[!?.,:;()$%'-]", text.lower())


def has_repeated_words(text):
    """Reject only clearly degenerate output: adjacent duplicate words or a
    repeated word trigram. Unlike rejecting every repeated word pair, this does
    not throw away naturally long emails that reuse a common phrase once."""
    words = [token for token in tokenize(text) if token[0].isalnum()]
    if any(a == b for a, b in zip(words, words[1:])):
        return True
    trigrams = list(zip(words, words[1:], words[2:]))
    return len(trigrams) != len(set(trigrams))


def detect_column(columns, candidates):
    lower = {str(c).lower(): c for c in columns}
    for candidate in candidates:
        if candidate in lower:
            return lower[candidate]
    return None


def normalize_label(value):
    s = str(value).strip().lower()
    positive = {"1", "spam", "phishing", "phish", "junk", "malicious", "1.0", "true"}
    negative = {"0", "ham", "legitimate", "legit", "normal", "benign", "0.0", "false"}
    if s in positive:
        return 1
    if s in negative:
        return 0
    try:
        n = float(s)
        if n == 1:
            return 1
        if n == 0:
            return 0
    except ValueError:
        pass
    return None


def load_data(args):
    df = pd.read_csv(args.data)
    text_col = args.text_col or detect_column(
        df.columns, ["body"]
    )
    label_col = args.label_col or detect_column(
        df.columns, ["label"]
    )
    if not text_col or not label_col:
        raise ValueError(
            f"Could not detect text/label columns. Found: {list(df.columns)}. "
            "Pass --text-col and --label-col explicitly."
        )

    work = df[[text_col, label_col]].copy()
    work.columns = ["text", "raw_label"]
    work["label"] = work["raw_label"].map(normalize_label)
    work["text"] = work["text"].fillna("").map(clean_email)
    work = work.dropna(subset=["label"])
    # Mail-system notices (e.g. mbox "internal format" records) are not emails.
    work = work[~work["text"].str.contains("internal format of your mail folder", regex=False)]
    work = work[work["text"].map(lambda t: len(tokenize(t))) >= getattr(args, "min_doc_tokens", 1)]
    work["label"] = work["label"].astype(int)

    if not (work["label"] == 1).any():
        raise ValueError(
            "No spam/phishing records (label 1) were found. "
            "Check your label values or extend normalize_label()."
        )
    return work, text_col, label_col


def build_vocab(texts, max_vocab):
    counts = Counter()
    for text in texts:
        counts.update(tokenize(text))
    vocab_tokens = [w for w, _ in counts.most_common(max(0, max_vocab - len(SPECIALS)))]
    itos = SPECIALS + [w for w in vocab_tokens if w not in SPECIALS]
    stoi = {w: i for i, w in enumerate(itos)}
    return stoi, itos


def encode(text, stoi, max_len):
    ids = [stoi[BOS]]
    ids.extend(stoi.get(tok, stoi[UNK]) for tok in tokenize(text)[: max_len - 2])
    ids.append(stoi[EOS])
    ids = ids[:max_len]
    ids += [stoi[PAD]] * (max_len - len(ids))
    return ids


def decode(ids, itos):
    words = []
    for idx in ids:
        token = itos[int(idx)]
        if token == EOS:
            break
        if token in (PAD, BOS, UNK):
            continue
        words.append(token)
    text = " ".join(words)
    text = re.sub(r"\s+([!?.,:;%)])", r"\1", text)
    text = re.sub(r"([(])\s+", r"\1", text)
    return text.strip()


def format_email(text):
    """Turn a decoded token string into a more readable email: rejoin hyphenated
    fragments, render redacted link/address placeholders, and capitalize
    sentence starts and the pronoun \"i\"."""
    text = re.sub(r"(\w)\s-\s(\w)", r"\1-\2", text)
    text = re.sub(r"\burl\b", "[link]", text)
    text = re.sub(r"\bemail\b", "[email]", text)
    text = re.sub(r"\bi\b", "I", text)

    def _cap(match):
        return match.group(1) + match.group(2).upper()

    text = re.sub(r"(^|[.!?]\s+)([a-z])", _cap, text)
    return text.strip()


def make_training_sequences(texts, stoi, max_len):
    """Build many training windows per email, each starting at a sentence
    boundary. Training on sentence starts (instead of only the first tokens of
    each email) gives the model far more varied beginnings and prevents it from
    collapsing onto a single opening such as \"dear sir\"."""
    sequences = []
    for text in texts:
        tokens = tokenize(text)
        if len(tokens) < 3:
            continue
        starts = [0]
        for i, tok in enumerate(tokens[:-1]):
            if tok in (".", "!", "?"):
                starts.append(i + 1)
        seen_starts = set()
        for start in starts:
            if start in seen_starts:
                continue
            seen_starts.add(start)
            window = tokens[start:start + max_len - 2]
            if len(window) >= 3:
                sequences.append(encode(" ".join(window), stoi, max_len))
    if not sequences:
        sequences = [encode(t, stoi, max_len) for t in texts]
    return np.array(sequences, dtype=np.int64)


class Generator(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, pad_idx):
        super().__init__()
        self.pad_idx = pad_idx
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)
        self.output = nn.Linear(hidden_dim, vocab_size)

    def forward(self, tokens):
        x = self.embedding(tokens)
        out, _ = self.lstm(x)
        return self.output(out)

    def step(self, token, state=None):
        x = self.embedding(token)
        out, state = self.lstm(x, state)
        return self.output(out[:, -1, :]), state

    @torch.no_grad()
    def sample(self, batch_size, max_len, bos_idx, eos_idx, temperature=1.0,
               top_k=0, no_repeat_ngram=0):
        device = next(self.parameters()).device
        token = torch.full((batch_size, 1), bos_idx, dtype=torch.long, device=device)
        state = None
        sequences = [token]
        log_probs = []
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

        for _ in range(max_len - 1):
            logits, state = self.step(token, state)
            logits = logits / max(temperature, 1e-4)
            logits[:, [self.pad_idx, bos_idx, SPECIALS.index(UNK)]] = float("-inf")
            if no_repeat_ngram > 0 and len(sequences) >= no_repeat_ngram:
                history = torch.cat(sequences, dim=1).tolist()
                for i, row in enumerate(history):
                    prefix = row[-(no_repeat_ngram - 1):] if no_repeat_ngram > 1 else []
                    for start in range(len(row) - no_repeat_ngram + 1):
                        if row[start:start + no_repeat_ngram - 1] == prefix:
                            banned = row[start + no_repeat_ngram - 1]
                            if banned != eos_idx:
                                logits[i, banned] = float("-inf")
            if top_k > 0:
                threshold = torch.topk(logits, min(top_k, logits.size(-1)), dim=-1).values[:, -1:]
                logits = logits.masked_fill(logits < threshold, float("-inf"))
            probs = F.softmax(logits, dim=-1)
            dist = torch.distributions.Categorical(probs)
            nxt = dist.sample()
            log_probs.append(dist.log_prob(nxt))
            nxt = torch.where(finished, torch.full_like(nxt, eos_idx), nxt)
            token = nxt.unsqueeze(1)
            sequences.append(token)
            finished |= nxt.eq(eos_idx)
            if finished.all():
                break

        seq = torch.cat(sequences, dim=1)
        if seq.size(1) < max_len:
            pad = torch.full((batch_size, max_len - seq.size(1)), 0, dtype=torch.long, device=device)
            seq = torch.cat([seq, pad], dim=1)
        return seq[:, :max_len], log_probs


class Discriminator(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, pad_idx):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.gru = nn.GRU(embedding_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_dim * 2, 1)

    def forward(self, tokens):
        mask = tokens.ne(PAD_IDX)
        x = self.embedding(tokens)
        out, _ = self.gru(x)
        lengths = mask.sum(dim=1).clamp(min=1)
        last = out[torch.arange(out.size(0), device=out.device), lengths - 1]
        return self.fc(last).squeeze(1)


def batches(array, batch_size, shuffle=True):
    idx = np.arange(len(array))
    if shuffle:
        np.random.shuffle(idx)
    for start in range(0, len(idx), batch_size):
        yield array[idx[start : start + batch_size]]


def pretrain_generator(generator, real_ids, args, device):
    optimizer = torch.optim.Adam(generator.parameters(), lr=args.pretrain_lr)
    data = torch.tensor(real_ids, dtype=torch.long, device=device)
    epoch_losses = []
    for epoch in range(args.pretrain_epochs):
        generator.train()
        losses = []
        for batch in batches(data, args.batch_size):
            inputs = batch[:, :-1]
            targets = batch[:, 1:]
            logits = generator(inputs)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=PAD_IDX,
            )
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(generator.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())
        mean_loss = float(np.mean(losses))
        epoch_losses.append(mean_loss)
        print(f"Generator pretraining {epoch + 1}/{args.pretrain_epochs}: loss={mean_loss:.4f}")
    return epoch_losses


def train_discriminator(discriminator, generator, real_ids, args, device):
    generator.eval()
    with torch.no_grad():
        fake_parts = []
        for _ in range(max(1, int(np.ceil(len(real_ids) / args.batch_size)))):
            fake, _ = generator.sample(
                args.batch_size, args.max_len, BOS_IDX, EOS_IDX, args.temperature
            )
            fake_parts.append(fake)
        fake_ids = torch.cat(fake_parts, dim=0)[: len(real_ids)]

    real = torch.tensor(real_ids, dtype=torch.long, device=device)
    fake = fake_ids.to(device)
    x = torch.cat([real, fake], dim=0)
    y = torch.cat(
        [torch.ones(len(real), device=device), torch.zeros(len(fake), device=device)]
    )
    optimizer = torch.optim.Adam(discriminator.parameters(), lr=args.discriminator_lr)
    discriminator.train()
    last_epoch_loss = None
    for _ in range(args.discriminator_epochs):
        perm = torch.randperm(len(x), device=device)
        epoch_losses = []
        for start in range(0, len(x), args.batch_size):
            ix = perm[start : start + args.batch_size]
            logits = discriminator(x[ix])
            loss = F.binary_cross_entropy_with_logits(logits, y[ix])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(discriminator.parameters(), 1.0)
            optimizer.step()
            epoch_losses.append(loss.item())
        if epoch_losses:
            last_epoch_loss = float(np.mean(epoch_losses))
    return last_epoch_loss


def rollout_reward(generator, discriminator, sequences, args, device):
    """
    Monte Carlo completion estimates Q(s_t, a_t): for each prefix, sample
    several completions and average the discriminator's probability that
    the completed sequence is real.
    """
    generator.eval()
    discriminator.eval()
    batch_size, seq_len = sequences.shape
    rewards = torch.zeros(batch_size, seq_len - 1, device=device)

    with torch.no_grad():
        for t in range(1, seq_len):
            valid = sequences[:, t].ne(PAD_IDX)
            if not valid.any():
                continue
            prefix = sequences[valid, : t + 1]
            estimates = []
            for _ in range(args.rollouts):
                # Rebuild recurrent state from all prefixes at once (batched).
                _, state = generator.lstm(generator.embedding(prefix))
                token = prefix[:, -1:]
                finished = token.squeeze(1).eq(EOS_IDX)
                generated = [prefix]
                for _step in range(seq_len - prefix.size(1)):
                    logits, state = generator.step(token, state)
                    logits[:, [generator.pad_idx, BOS_IDX, SPECIALS.index(UNK)]] = float("-inf")
                    probs = F.softmax(logits / max(args.temperature, 1e-4), dim=-1)
                    nxt = torch.multinomial(probs, 1).squeeze(1)
                    # Rows that already emitted EOS are padded afterwards.
                    nxt = torch.where(finished, torch.full_like(nxt, PAD_IDX), nxt)
                    finished |= nxt.eq(EOS_IDX)
                    token = nxt.unsqueeze(1)
                    generated.append(token)
                full = torch.cat(generated, dim=1)[:, :seq_len]
                estimates.append(torch.sigmoid(discriminator(full)))
            rewards[valid, t - 1] = torch.stack(estimates).mean(dim=0)
    return rewards


def adversarial_train(generator, discriminator, real_ids, args, device):
    gen_optimizer = torch.optim.Adam(generator.parameters(), lr=args.generator_lr)
    data = torch.tensor(real_ids, dtype=torch.long, device=device)
    generator_losses = []
    discriminator_losses = []

    for epoch in range(args.adversarial_epochs):
        generator.train()
        epoch_losses = []
        steps = max(1, int(np.ceil(len(data) / args.batch_size)))
        if args.adversarial_steps > 0:
            steps = min(steps, args.adversarial_steps)
        for _ in range(steps):
            sampled, _ = generator.sample(
                args.batch_size, args.max_len, BOS_IDX, EOS_IDX, args.temperature
            )
            rewards = rollout_reward(generator, discriminator, sampled, args, device)
            generator.train()

            # Recompute differentiable log probabilities for sampled actions.
            logits = generator(sampled[:, :-1])
            log_probs = F.log_softmax(logits, dim=-1)
            chosen = log_probs.gather(2, sampled[:, 1:].unsqueeze(-1)).squeeze(-1)
            mask = sampled[:, 1:].ne(PAD_IDX).float()
            # A mean-reward baseline reduces policy-gradient variance.
            baseline = (rewards * mask).sum() / mask.sum().clamp(min=1)
            loss = -(chosen * (rewards - baseline) * mask).sum() / mask.sum().clamp(min=1)

            # Interleave a supervised step on real text so the policy update
            # cannot drift into degenerate, repetitive output (mode collapse).
            if args.mle_weight > 0:
                real = data[torch.randint(0, len(data), (args.batch_size,), device=device)]
                real_logits = generator(real[:, :-1])
                loss = loss + args.mle_weight * F.cross_entropy(
                    real_logits.reshape(-1, real_logits.size(-1)),
                    real[:, 1:].reshape(-1),
                    ignore_index=PAD_IDX,
                )

            gen_optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(generator.parameters(), 1.0)
            gen_optimizer.step()
            epoch_losses.append(loss.item())

        discriminator_loss = train_discriminator(discriminator, generator, real_ids, args, device)
        generator_loss = float(np.mean(epoch_losses))
        generator_losses.append(generator_loss)
        discriminator_losses.append(discriminator_loss)
        print(
            f"Adversarial epoch {epoch + 1}/{args.adversarial_epochs}: "
            f"policy_loss={generator_loss:.4f}"
        )
    return generator_losses, discriminator_losses


def main():
    total_start = time.perf_counter()
    parser = argparse.ArgumentParser(description="Train SeqGAN and generate synthetic phishing emails.")
    parser.add_argument(
        "--data", default="src/dataset/Nazario.csv",
        help="Labeled email CSV. Phishing-only datasets (e.g. Nazario) are supported.",
    )
    parser.add_argument("--output", default="src/dataset/seqgan_generated_phishing.csv")
    parser.add_argument("--text-col", default=None)
    parser.add_argument("--label-col", default=None)
    parser.add_argument("--num-generate", type=int, default=1000)
    parser.add_argument("--max-vocab", type=int, default=4000)
    parser.add_argument("--max-len", type=int, default=60)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--pretrain-epochs", type=int, default=8)
    parser.add_argument("--pretrain-lr", type=float, default=0.003)
    parser.add_argument("--adversarial-epochs", type=int, default=1)
    parser.add_argument("--adversarial-steps", type=int, default=20,
                        help="Max policy-gradient steps per adversarial epoch; 0 means one pass over the data.")
    parser.add_argument("--mle-weight", type=float, default=1.0,
                        help="Weight of the interleaved supervised loss during adversarial training.")
    parser.add_argument("--discriminator-epochs", type=int, default=2)
    parser.add_argument("--rollouts", type=int, default=2)
    parser.add_argument("--generator-lr", type=float, default=0.0005)
    parser.add_argument("--discriminator-lr", type=float, default=0.001)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--generation-temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40, help="Sampling vocabulary cutoff; 0 disables it.")
    parser.add_argument("--no-repeat-ngram", type=int, default=3, help="Block repeated n-grams; 0 disables it.")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-tokens", type=int, default=12)
    parser.add_argument("--min-doc-tokens", type=int, default=8,
                        help="Drop training emails with fewer tokens after cleaning.")
    parser.add_argument("--max-attempts-factor", type=int, default=10)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()

    if args.num_generate < 1:
        parser.error("--num-generate must be at least 1")
    if args.top_k < 0 or args.no_repeat_ngram < 0 or args.generation_temperature <= 0:
        parser.error("--top-k and --no-repeat-ngram must be nonnegative and --generation-temperature positive")

    set_seed(args.seed)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Using dataset: {args.data}")
    df, text_col, label_col = load_data(args)
    print(f"Loaded {len(df)} usable records; text='{text_col}', label='{label_col}'")
    print("Label counts:", df["label"].value_counts().sort_index().to_dict())

    # Split FIRST. Only phishing examples in the training partition train SeqGAN.
    # Phishing-only datasets (one class) cannot be stratified.
    stratify = df["label"] if df["label"].nunique() > 1 else None
    train_df, test_df = train_test_split(
        df, test_size=args.test_size, random_state=args.seed, stratify=stratify
    )
    phishing_train = train_df.loc[train_df["label"] == 1, "text"].tolist()
    if len(phishing_train) < 20:
        raise ValueError(
            f"Only {len(phishing_train)} phishing training emails found. "
            "SeqGAN needs a larger training set for a meaningful experiment."
        )
    print(f"Real phishing emails used for SeqGAN training: {len(phishing_train)}")
    print(f"Held-out real test records (not used for generation): {len(test_df)}")

    global PAD_IDX, BOS_IDX, EOS_IDX
    stoi, itos = build_vocab(phishing_train, args.max_vocab)
    PAD_IDX, BOS_IDX, EOS_IDX = stoi[PAD], stoi[BOS], stoi[EOS]
    print(f"Vocabulary size: {len(itos)}")

    encoded = make_training_sequences(phishing_train, stoi, args.max_len)
    print(f"Training sequences (sentence-start windows): {len(encoded)}")

    generator = Generator(len(itos), args.embedding_dim, args.hidden_dim, PAD_IDX).to(device)
    discriminator = Discriminator(len(itos), args.embedding_dim, args.hidden_dim, PAD_IDX).to(device)

    print("\nStage 1: supervised generator pretraining")
    pretraining_start = time.perf_counter()
    pretraining_losses = pretrain_generator(generator, encoded, args, device)
    pretraining_seconds = time.perf_counter() - pretraining_start

    print("\nStage 2: SeqGAN adversarial training")
    adversarial_start = time.perf_counter()
    adversarial_generator_losses, adversarial_discriminator_losses = adversarial_train(
        generator, discriminator, encoded, args, device
    )
    adversarial_seconds = time.perf_counter() - adversarial_start

    print("\nGenerating synthetic phishing emails...")
    generation_start = time.perf_counter()
    generated = []
    seen = set(phishing_train)
    attempts = 0
    max_attempts = args.num_generate * args.max_attempts_factor
    generator.eval()

    with torch.no_grad():
        while len(generated) < args.num_generate and attempts < max_attempts:
            remaining = min(args.batch_size, args.num_generate - len(generated))
            samples, _ = generator.sample(
                remaining, args.max_len, BOS_IDX, EOS_IDX, args.generation_temperature,
                top_k=args.top_k, no_repeat_ngram=args.no_repeat_ngram
            )
            for row in samples.cpu().numpy():
                text = decode(row, itos)
                attempts += 1
                if len(tokenize(text)) < args.min_tokens:
                    continue
                if has_repeated_words(text):
                    continue
                if text in seen:
                    continue
                seen.add(text)
                generated.append(text)
                if len(generated) >= args.num_generate:
                    break
            if attempts >= max_attempts:
                break

    if not generated:
        raise RuntimeError(
            "The generator produced no usable unique samples. Try more pretraining, "
            "a larger vocabulary, a larger max length, or inspect the input data."
        )

    output = pd.DataFrame({
        "body": [format_email(text) for text in generated],
        "label": ["phishing"] * len(generated),
        "source": ["SeqGAN"] * len(generated),
    })
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(out_path, index=False, encoding="utf-8")
    generation_seconds = time.perf_counter() - generation_start

    metadata = {
        "hyperparameters": {
            "pretrain_epochs": args.pretrain_epochs,
            "adversarial_epochs": args.adversarial_epochs,
            "discriminator_epochs": args.discriminator_epochs,
            "discriminator_epochs_run": args.adversarial_epochs * args.discriminator_epochs,
            "adversarial_steps": args.adversarial_steps,
            "batch_size": args.batch_size,
            "pretrain_lr": args.pretrain_lr,
            "generator_lr": args.generator_lr,
            "discriminator_lr": args.discriminator_lr,
            "rollouts": args.rollouts,
            "mle_weight": args.mle_weight,
            "max_len": args.max_len,
            "vocab_size": len(itos),
        },
        "timings_seconds": {
            "pretraining": pretraining_seconds,
            "adversarial_training": adversarial_seconds,
            "seqgan_training": pretraining_seconds + adversarial_seconds,
            "generation": generation_seconds,
            "total": time.perf_counter() - total_start,
        },
        "losses": {
            "pretraining": pretraining_losses,
            "adversarial_generator": adversarial_generator_losses,
            "adversarial_discriminator": adversarial_discriminator_losses,
        },
    }
    metadata_path = training_metadata_path(out_path)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    loss_curve_path = out_path.with_name(f"{out_path.stem}_loss_curve.png")
    plotted_path = plot_loss_curves(metadata, loss_curve_path)

    print(f"\nSaved {len(output)} synthetic phishing emails to: {out_path}")
    if len(output) < args.num_generate:
        print(
            f"NOTE: Requested {args.num_generate}, but generated {len(output)} unique "
            "samples before reaching the attempt limit."
        )
    print("Output columns: body, label, source")
    print("Reminder: evaluate only against a separate, fully real held-out test set.")
    print("\n===== NUMBERS =====")
    discriminator_epochs_run = args.adversarial_epochs * args.discriminator_epochs
    print(f"Epochs run (pretrain/adversarial/discriminator): {args.pretrain_epochs}/{args.adversarial_epochs}/{discriminator_epochs_run}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rates (pretrain/generator/discriminator): {args.pretrain_lr:g}/{args.generator_lr:g}/{args.discriminator_lr:g}")
    print(f"Rollouts: {args.rollouts}")
    print(f"SeqGAN training time: {metadata['timings_seconds']['seqgan_training']:.2f} seconds")
    print(f"Total generator run time: {metadata['timings_seconds']['total']:.2f} seconds")
    print(f"Training numbers saved to: {metadata_path}")
    if plotted_path:
        print(f"Loss curve saved to: {plotted_path}")


if __name__ == "__main__":
    main()
