"""Matplotlib figures for the results notebook. Each function takes the loaded results and returns a Figure."""

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

BYTES_PER_GB = 1e9
MS_PER_S = 1e3
BAR_GAP = 0.04  # a small surface gap between adjacent bars in a group


@dataclass(frozen=True)
class Palette:
    """Colors by role. Series colors follow the model (by index), never its rank."""

    series: tuple[str, ...]
    text_primary: str
    text_secondary: str
    grid: str
    surface: str


# Validated categorical slots 1-2 (blue, orange) of the reference data-viz palette.
DEFAULT_PALETTE = Palette(
    series=("#2a78d6", "#eb6834"),
    text_primary="#0b0b0b",
    text_secondary="#52514e",
    grid="#e4e3df",
    surface="#fcfcfb",
)


def apply_style(palette: Palette) -> None:
    """Set recessive axes/grids and text-colored labels for every later figure."""
    plt.rcParams.update({
        "figure.facecolor": palette.surface,
        "axes.facecolor": palette.surface,
        "axes.edgecolor": palette.grid,
        "axes.labelcolor": palette.text_secondary,
        "axes.titlecolor": palette.text_primary,
        "axes.titlesize": 12,
        "axes.titleweight": "semibold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "grid.color": palette.grid,
        "grid.linewidth": 0.8,
        "xtick.color": palette.text_secondary,
        "ytick.color": palette.text_secondary,
        "legend.frameon": False,
        "legend.labelcolor": palette.text_primary,
        "font.size": 10,
    })


def _grouped_bars(
    ax: Axes,
    categories: list[str],
    values_by_model: dict[str, list[float]],
    palette: Palette,
    value_format: str,
    errors_by_model: dict[str, list[float]] | None,
) -> None:
    """Draw one bar per (category, model), direct-labelled with its value."""
    positions = np.arange(len(categories))
    width = (1.0 - 0.3) / len(values_by_model)
    for index, (model, values) in enumerate(values_by_model.items()):
        offsets = positions + (index - (len(values_by_model) - 1) / 2) * width
        errors = errors_by_model[model] if errors_by_model else None
        bars = ax.bar(
            offsets, values, width - BAR_GAP, label=model, color=palette.series[index],
            yerr=errors, error_kw={"ecolor": palette.text_secondary, "elinewidth": 1, "capsize": 3},
        )
        ax.bar_label(bars, labels=[value_format.format(v) for v in values],
                     padding=3, color=palette.text_primary, fontsize=9)
    ax.set_xticks(positions, categories)
    ax.margins(y=0.15)


def _figure_legend(fig: Figure, source_ax: Axes, series_count: int) -> None:
    """One shared legend row above a multi-panel figure."""
    fig.legend(*source_ax.get_legend_handles_labels(), loc="upper center",
               ncols=series_count, bbox_to_anchor=(0.5, 1.07))


def plot_storage(models: list[dict], palette: Palette) -> Figure:
    """Four ways of measuring model size, in GB, side by side."""
    categories = ["Theoretical\n(1.58-bit ternary)", "Packed on disk\n(checkpoint)", "In memory\n(this runtime)", "If stored as bf16"]
    keys = ["theoretical_bytes", "checkpoint_bytes", "resident_bytes", "bf16_equivalent_bytes"]
    values = {m["label"]: [m["footprint"][k] / BYTES_PER_GB for k in keys] for m in models}
    fig, ax = plt.subplots(figsize=(10, 4.2))
    _grouped_bars(ax, categories, values, palette, "{:.2f} GB", None)
    ax.set_ylabel("Weight storage (GB)")
    ax.set_title("How big is each model? It depends which bytes you count")
    _figure_legend(fig, ax, len(models))
    fig.tight_layout()
    return fig


def plot_weight_histograms(models: list[dict], palette: Palette) -> Figure:
    """Small multiples: distribution of one layer's weights, scaled by mean |w|."""
    fig, axes = plt.subplots(1, len(models), figsize=(10, 3.6), sharey=True)
    for index, (ax, model) in enumerate(zip(np.atleast_1d(axes), models)):
        histogram = model["weights"]["histogram"]
        edges = np.array(histogram["edges"])
        ax.bar(edges[:-1], histogram["counts"], width=np.diff(edges) * 0.9, align="edge",
               color=palette.series[index])
        ax.set_title(model["label"])
        ax.set_xlabel("weight / mean |weight|")
    np.atleast_1d(axes)[0].set_ylabel("Share of weights")
    fig.suptitle(f"Weight values in {models[0]['weights']['layer']}", color=palette.text_primary)
    fig.tight_layout()
    return fig


def plot_language_modelling(models: list[dict], palette: Palette) -> Figure:
    """Small multiples: perplexity and bits-per-byte (separate axes, never a dual axis)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, key, title, fmt in [
        (axes[0], "perplexity", "Perplexity (lower is better)", "{:.2f}"),
        (axes[1], "bits_per_byte", "Bits per byte (lower is better)", "{:.3f}"),
    ]:
        values = {m["label"]: [m["perplexity"][key]] for m in models}
        _grouped_bars(ax, [models[0]["perplexity"]["dataset"]], values, palette, fmt, None)
        ax.set_title(title)
    _figure_legend(fig, axes[0], len(models))
    fig.tight_layout()
    return fig


def plot_task_accuracy(models: list[dict], palette: Palette, chance_by_task: dict[str, float]) -> Figure:
    """Zero-shot accuracy with ±1 standard error, one panel per scoring rule."""
    tasks = [t["task"] for t in models[0]["tasks"]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, key, title in [
        (axes[0], "accuracy", "Accuracy (raw log-likelihood)"),
        (axes[1], "accuracy_norm", "Accuracy (length-normalised)"),
    ]:
        values = {m["label"]: [100 * t[key] for t in m["tasks"]] for m in models}
        errors = {m["label"]: [100 * t[f"{key}_stderr"] for t in m["tasks"]] for m in models}
        _grouped_bars(ax, tasks, values, palette, "{:.1f}%", errors)
        for position, task in enumerate(tasks):
            ax.hlines(100 * chance_by_task[task], position - 0.4, position + 0.4,
                      colors=palette.text_secondary, linestyles="dashed", linewidth=1)
        ax.set_title(title)
    axes[0].set_ylabel("Accuracy (%)  - dashed = random guessing")
    _figure_legend(fig, axes[0], len(models))
    fig.tight_layout()
    return fig


def plot_speed(models: list[dict], palette: Palette) -> Figure:
    """Small multiples: time-to-first-token and decode throughput."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    ttft = {m["label"]: [MS_PER_S * m["speed"]["time_to_first_token_s"]["median_s"]] for m in models}
    decode = {m["label"]: [m["speed"]["decode_tokens_per_s"]] for m in models}
    _grouped_bars(axes[0], ["prefill"], ttft, palette, "{:.0f} ms", None)
    axes[0].set_title("Time to first token (lower is better)")
    _grouped_bars(axes[1], ["decode"], decode, palette, "{:.1f} tok/s", None)
    axes[1].set_title("Decode throughput (higher is better)")
    _figure_legend(fig, axes[0], len(models))
    fig.tight_layout()
    return fig


def plot_quality_vs_size(models: list[dict], palette: Palette) -> Figure:
    """Scatter of language-modelling quality against checkpoint size - the efficiency frontier."""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for index, model in enumerate(models):
        size_gb = model["footprint"]["checkpoint_bytes"] / BYTES_PER_GB
        bpb = model["perplexity"]["bits_per_byte"]
        ax.scatter(size_gb, bpb, s=90, color=palette.series[index], edgecolor=palette.surface, linewidth=2, zorder=3)
        ax.annotate(f"{model['label']}\n{size_gb:.2f} GB, {bpb:.3f} bpb", (size_gb, bpb),
                    xytext=(10, 6), textcoords="offset points", color=palette.text_primary, fontsize=9)
    ax.set_xlim(0, None)
    ax.margins(x=0.25, y=0.3)
    ax.grid(axis="x")
    ax.set_xlabel("Checkpoint size on disk (GB)")
    ax.set_ylabel("Bits per byte on WikiText-2 (lower is better)")
    ax.set_title("Quality vs. size: down-and-left is better")
    return fig
