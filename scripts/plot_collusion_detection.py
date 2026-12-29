"""Generate publication-ready collusion-detection figures.

Replace every ``None`` in AVERAGING_RESULTS and BLOCKWISE_RESULTS with the
measured detection rate. No CSV file is required.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# Experimental results. Values follow the order in the colluder-count arrays.
AVERAGING_COLLUDERS = np.array([2, 3, 5, 8, 12, 20, 30, 50])
AVERAGING_RESULTS = {
    "FMNIST": np.array([100, 100, 100, 100, 72.22, 36.67, 16.67, 12.3]),
    "CIFAR-10": np.array([100, 100, 93.3, 45.83, 33.3, 18.3, 11.1, 8]),
    "CIFAR-100": np.array([100, 100, 46.67, 20.83, 11.11, 6.67, 5.6, 4]),
}

BLOCKWISE_COLLUDERS = np.array([2, 3, 4, 5, 6, 7, 8])
BLOCKWISE_RESULTS = {
    "CIFAR-10": np.array([100, 73.3, 41.67, 20, 16.67, 9.52, 8.3]),
    "CIFAR-100": np.array([100, 66.7, 25, 20, 11.1, 9.52, 4.16]),
}

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "collusion_detection"

OKABE_ITO = {
    "FMNIST": "#0072B2",
    "CIFAR-10": "#E69F00",
    "CIFAR-100": "#009E73",
}
MARKERS = {
    "FMNIST": "o",
    "CIFAR-10": "s",
    "CIFAR-100": "^",
}

plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.size": 10,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def validate_results(
    colluders: np.ndarray,
    results: dict[str, np.ndarray],
    result_name: str,
) -> dict[str, np.ndarray]:
    """Reject incomplete or invalid experimental results."""
    validated: dict[str, np.ndarray] = {}
    for dataset, rates in results.items():
        if len(rates) != len(colluders):
            raise ValueError(
                f"{result_name}/{dataset}: expected {len(colluders)} values, "
                f"received {len(rates)}"
            )
        if any(value is None for value in rates):
            raise ValueError(
                f"{result_name}/{dataset}: replace every None with a measured "
                "detection rate before generating the paper figure"
            )

        numeric_rates = rates.astype(float)
        if not np.all(np.isfinite(numeric_rates)):
            raise ValueError(f"{result_name}/{dataset}: rates must be finite")
        if np.any((numeric_rates < 0) | (numeric_rates > 100)):
            raise ValueError(
                f"{result_name}/{dataset}: rates must be between 0 and 100"
            )
        validated[dataset] = numeric_rates
    return validated


def plot_detection_rates(
    colluders: np.ndarray,
    results: dict[str, np.ndarray],
    output_path: Path,
    *,
    blockwise_note: bool = False,
) -> None:
    """Draw one single-column, publication-ready PDF figure."""
    fig, ax = plt.subplots(figsize=(3.5, 2.5), dpi=600)

    for dataset, rates in results.items():
        ax.plot(
            colluders,
            rates,
            marker=MARKERS[dataset],
            markersize=3,
            linewidth=1.0,
            label=dataset,
            color=OKABE_ITO[dataset],
        )

    ax.set_xlabel("Number of colluders")
    ax.set_ylabel("Detection Rate (%)")
    ax.set_xticks(colluders)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle="--", alpha=0.5, linewidth=0.5)
    ax.legend(frameon=False, fontsize=7)

    if blockwise_note:
        ax.text(
            0.5,
            0.02,
            "Block-wise construction supports at most 8 colluders.",
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=6.5,
        )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, format="pdf", dpi=600, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    averaging_results = validate_results(
        AVERAGING_COLLUDERS,
        AVERAGING_RESULTS,
        "AVERAGING_RESULTS",
    )
    blockwise_results = validate_results(
        BLOCKWISE_COLLUDERS,
        BLOCKWISE_RESULTS,
        "BLOCKWISE_RESULTS",
    )

    plot_detection_rates(
        AVERAGING_COLLUDERS,
        averaging_results,
        OUTPUT_DIR / "averaging_collusion_detection_rate.pdf",
    )
    plot_detection_rates(
        BLOCKWISE_COLLUDERS,
        blockwise_results,
        OUTPUT_DIR / "blockwise_collusion_detection_rate.pdf",
        blockwise_note=True,
    )
    print(f"Saved publication figures to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
