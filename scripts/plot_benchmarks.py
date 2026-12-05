"""Phase 04 evaluation script: summarize CSV logs and plot convergence and speedup."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass(frozen=True)
class RunSummary:
    """Aggregated scaling and accuracy summary for a single training run."""

    label: str
    world_size: int
    epochs: int
    mean_epoch_time_sec: float
    mean_throughput_img_per_sec: float
    best_val_dice: float
    final_val_loss: float
    speedup_vs_single: float | None


def load_benchmark_csv(csv_path: str | Path) -> list[dict[str, float]]:
    """Load numeric per-epoch rows from a BenchmarkLogger CSV file."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Benchmark CSV not found: {path}")

    rows: list[dict[str, float]] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rows.append({k: float(v) for k, v in row.items()})

    if not rows:
        raise ValueError(f"Benchmark CSV is empty: {path}")
    return rows


def summarize_runs(csv_paths: list[Path]) -> tuple[dict[str, list[dict[str, float]]], list[RunSummary]]:
    """Load run CSVs and compute speedup relative to the single-node baseline."""
    loaded: dict[str, list[dict[str, float]]] = {}
    raw_summaries: list[tuple[str, int, int, float, float, float, float]] = []

    for path in sorted(csv_paths):
        rows = load_benchmark_csv(path)
        world_size = int(rows[0]["world_size"])
        label = path.stem.replace("metrics_", "")
        loaded[label] = rows

        mean_time = sum(r["epoch_time_sec"] for r in rows) / len(rows)
        mean_tp = sum(r["throughput_img_per_sec"] for r in rows) / len(rows)
        best_dice = max(r["val_dice"] for r in rows)
        final_loss = rows[-1]["val_loss"]
        raw_summaries.append(
            (label, world_size, len(rows), mean_time, mean_tp, best_dice, final_loss)
        )

    baseline_times = [item[3] for item in raw_summaries if item[1] == 1]
    t1 = baseline_times[0] if baseline_times else None

    summaries: list[RunSummary] = []
    for label, ws, epochs, mean_time, mean_tp, best_dice, final_loss in sorted(
        raw_summaries, key=lambda x: (x[1], x[0])
    ):
        speedup = (t1 / mean_time) if (t1 is not None and mean_time > 0) else None
        summaries.append(
            RunSummary(
                label=label,
                world_size=ws,
                epochs=epochs,
                mean_epoch_time_sec=mean_time,
                mean_throughput_img_per_sec=mean_tp,
                best_val_dice=best_dice,
                final_val_loss=final_loss,
                speedup_vs_single=speedup,
            )
        )
    return loaded, summaries


def save_summary_csv(summaries: list[RunSummary], output_path: Path) -> None:
    """Write aggregated scaling metrics to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "label",
        "world_size",
        "epochs",
        "mean_epoch_time_sec",
        "mean_throughput_img_per_sec",
        "best_val_dice",
        "final_val_loss",
        "speedup_vs_single",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for s in summaries:
            writer.writerow(
                {
                    "label": s.label,
                    "world_size": s.world_size,
                    "epochs": s.epochs,
                    "mean_epoch_time_sec": round(s.mean_epoch_time_sec, 3),
                    "mean_throughput_img_per_sec": round(s.mean_throughput_img_per_sec, 3),
                    "best_val_dice": round(s.best_val_dice, 4),
                    "final_val_loss": round(s.final_val_loss, 4),
                    "speedup_vs_single": (
                        round(s.speedup_vs_single, 3)
                        if s.speedup_vs_single is not None
                        else ""
                    ),
                }
            )


def plot_benchmarks(
    loaded: dict[str, list[dict[str, float]]],
    summaries: list[RunSummary],
    output_dir: Path,
) -> tuple[Path, Path]:
    """Generate convergence and multi-VM scaling comparison PNG plots."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Convergence plot: Val Loss & Val Dice across epochs
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for s in summaries:
        rows = loaded[s.label]
        epochs = [r["epoch"] for r in rows]
        axes[0].plot(epochs, [r["val_loss"] for r in rows], marker="o", label=s.label)
        axes[1].plot(epochs, [r["val_dice"] for r in rows], marker="o", label=s.label)

    axes[0].set_title("Validation Loss vs. Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Dice-CE Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].set_title("Validation Dice Score vs. Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Dice Score")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    conv_path = output_dir / "benchmark_convergence.png"
    fig.savefig(conv_path, dpi=150)
    plt.close(fig)

    # 2. Scaling plot: Mean epoch time & speedup vs. world_size
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    labels = [f"{s.label}\n(N={s.world_size})" for s in summaries]
    times = [s.mean_epoch_time_sec for s in summaries]
    throughputs = [s.mean_throughput_img_per_sec for s in summaries]

    axes[0].bar(labels, times, color="#1f6feb")
    axes[0].set_title("Mean Epoch Wall Time (Lower is Better)")
    axes[0].set_ylabel("Seconds / Epoch")
    axes[0].grid(True, axis="y", alpha=0.3)

    if any(s.speedup_vs_single is not None for s in summaries):
        speedups = [s.speedup_vs_single or 0.0 for s in summaries]
        axes[1].bar(labels, speedups, color="#2da44e")
        axes[1].axhline(1.0, color="#6e7781", linestyle="--", linewidth=1)
        axes[1].set_title("Speedup S_N = T_1 / T_N (Higher is Better)")
        axes[1].set_ylabel("Speedup (x)")
    else:
        axes[1].bar(labels, throughputs, color="#2da44e")
        axes[1].set_title("Training Throughput")
        axes[1].set_ylabel("Images / sec")
    axes[1].grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    scale_path = output_dir / "benchmark_scaling.png"
    fig.savefig(scale_path, dpi=150)
    plt.close(fig)

    return conv_path, scale_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot distributed training convergence and multi-VM speedup."
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results",
        help="Directory containing metrics_*.csv files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir)
    csv_paths = sorted(results_dir.glob("metrics_*.csv"))
    if not csv_paths:
        raise FileNotFoundError(
            f"No metrics_*.csv files found in {results_dir}. Run training first."
        )

    loaded, summaries = summarize_runs(csv_paths)
    summary_csv = results_dir / "benchmark_summary.csv"
    save_summary_csv(summaries, summary_csv)
    conv_path, scale_path = plot_benchmarks(loaded, summaries, results_dir)

    print("Benchmark Summary:")
    for s in summaries:
        sp = f"{s.speedup_vs_single:.2f}x" if s.speedup_vs_single is not None else "n/a"
        print(
            f"  - {s.label} (N={s.world_size}): "
            f"{s.mean_epoch_time_sec:.2f}s/epoch | "
            f"{s.mean_throughput_img_per_sec:.2f} img/s | "
            f"best_dice={s.best_val_dice:.4f} | speedup={sp}"
        )
    print(f"Saved: {summary_csv}, {conv_path}, {scale_path}")


if __name__ == "__main__":
    main()
