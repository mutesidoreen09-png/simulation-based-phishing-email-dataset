"""Shared helpers for SeqGAN training metadata and loss-curve figures."""

import warnings
from pathlib import Path


def training_metadata_path(output_path):
    """Return the sidecar JSON path associated with a generated CSV path."""
    output_path = Path(output_path)
    return output_path.with_name(f"{output_path.stem}_training.json")


def plot_loss_curves(metadata, path):
    """Plot available generator and discriminator losses; return the saved path."""
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
    except ImportError as exc:
        warnings.warn(f"Skipping loss-curve figure because matplotlib is unavailable: {exc}")
        return None

    losses = metadata.get("losses", {})
    curves = (
        ("Generator pretraining (MLE)", losses.get("pretraining", [])),
        ("Adversarial generator", losses.get("adversarial_generator", [])),
        ("Adversarial discriminator", losses.get("adversarial_discriminator", [])),
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 5))
    for label, values in curves:
        values = [value for value in (values or []) if value is not None]
        if values:
            axis.plot(range(1, len(values) + 1), values, marker="o", label=label)
    axis.set_title("SeqGAN training loss")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Loss")
    axis.grid(True, alpha=0.3)
    if axis.lines:
        axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path