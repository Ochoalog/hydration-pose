import argparse
import csv
from datetime import datetime
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


NUMERIC_FIELDS = [
    "confidence",
    "mouth_bottle_distance",
    "left_hand_bottle_distance",
    "right_hand_bottle_distance",
    "inference_ms",
    "fps",
]


def read_log(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        normalize_legacy_row(row)
        for field in NUMERIC_FIELDS:
            row[field] = parse_float(row.get(field))
        row["drink_detected"] = str(row.get("drink_detected", "")).lower() == "true"
        row["frame"] = int(row["frame"]) if row.get("frame") else 0
    return rows


def parse_float(value):
    if value in (None, ""):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def normalize_legacy_row(row: dict):
    if row.get("fps") or row.get("inference_ms"):
        return
    if parse_float(row.get("hydration_state")) is None:
        return

    legacy_drink = row.get("right_hand_bottle_distance", "")
    legacy_inference = row.get("hydration_state", "")
    legacy_fps = row.get("drink_detected", "")
    row["right_hand_bottle_distance"] = ""
    row["hydration_state"] = ""
    row["drink_detected"] = legacy_drink
    row["inference_ms"] = legacy_inference
    row["fps"] = legacy_fps


def values(rows: list[dict], field: str) -> list[float]:
    return [row[field] for row in rows if row.get(field) is not None]


def parse_time(value: str):
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def elapsed_minutes(rows: list[dict]) -> float:
    if len(rows) < 2:
        return 0.0
    start = parse_time(rows[0].get("timestamp", ""))
    end = parse_time(rows[-1].get("timestamp", ""))
    if not start or not end:
        return 0.0
    seconds = max((end - start).total_seconds(), 0.0)
    return seconds / 60.0


def mean_time_between_drinks(rows: list[dict]) -> float:
    event_times = [parse_time(row.get("timestamp", "")) for row in rows if row.get("drink_detected")]
    event_times = [time for time in event_times if time is not None]
    if len(event_times) < 2:
        return 0.0
    gaps = [
        (event_times[index] - event_times[index - 1]).total_seconds()
        for index in range(1, len(event_times))
    ]
    return mean(gaps)


def summarize_model(rows: list[dict]) -> dict:
    fps_values = values(rows, "fps")
    confidence_values = values(rows, "confidence")
    inference_values = values(rows, "inference_ms")
    drink_count = sum(1 for row in rows if row.get("drink_detected"))
    minutes = elapsed_minutes(rows)
    return {
        "frames": len(rows),
        "objects_detected": sum(1 for row in rows if row.get("class")),
        "drinks_detected": drink_count,
        "drinks_per_minute": drink_count / minutes if minutes > 0 else 0.0,
        "mean_seconds_between_drinks": mean_time_between_drinks(rows),
        "fps_mean": mean(fps_values) if fps_values else 0.0,
        "fps_min": min(fps_values) if fps_values else 0.0,
        "fps_max": max(fps_values) if fps_values else 0.0,
        "confidence_mean": mean(confidence_values) if confidence_values else 0.0,
        "latency_mean": mean(inference_values) if inference_values else 0.0,
        "precision": None,
        "recall": None,
        "f1": None,
    }


def write_model_summary(path: Path, label: str, rows: list[dict]):
    summary = summarize_model(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"{label} Hydration Experiment Summary",
        "",
        "Hydration system",
        f"total_drinks_detected: {summary['drinks_detected']}",
        f"drinks_per_minute: {summary['drinks_per_minute']:.4f}",
        f"mean_seconds_between_drinks: {summary['mean_seconds_between_drinks']:.2f}",
        "",
        "Detection",
        f"total_objects_detected: {summary['objects_detected']}",
        f"mean_confidence: {summary['confidence_mean']:.4f}",
        "precision: requires annotated ground truth",
        "recall: requires annotated ground truth",
        "f1: requires annotated ground truth",
        "",
        "Real time",
        f"frames: {summary['frames']}",
        f"mean_fps: {summary['fps_mean']:.2f}",
        f"min_fps: {summary['fps_min']:.2f}",
        f"max_fps: {summary['fps_max']:.2f}",
        f"mean_latency_ms: {summary['latency_mean']:.2f}",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_combined_summary(path: Path, rows_by_model: dict[str, list[dict]]):
    lines = [
        "Hydration Detection Experiment Summary",
        "",
        "Precision, Recall and F1 require annotated ground truth. Use evaluate_yolo_models.py with a YOLO dataset.",
        "",
    ]
    for label, rows in rows_by_model.items():
        summary = summarize_model(rows)
        lines.extend(
            [
                label,
                f"frames: {summary['frames']}",
                f"total_objects_detected: {summary['objects_detected']}",
                f"total_drinks_detected: {summary['drinks_detected']}",
                f"drinks_per_minute: {summary['drinks_per_minute']:.4f}",
                f"mean_seconds_between_drinks: {summary['mean_seconds_between_drinks']:.2f}",
                f"mean_fps: {summary['fps_mean']:.2f}",
                f"min_fps: {summary['fps_min']:.2f}",
                f"max_fps: {summary['fps_max']:.2f}",
                f"mean_latency_ms: {summary['latency_mean']:.2f}",
                f"mean_confidence: {summary['confidence_mean']:.4f}",
                "",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def histogram(rows_by_model: dict[str, list[dict]], field: str, title: str, output: Path):
    plt.figure(figsize=(9, 5))
    plotted = False
    for label, rows in rows_by_model.items():
        data = values(rows, field)
        if data:
            plt.hist(data, bins=25, alpha=0.55, label=label)
            plotted = True
    plt.title(title)
    plt.xlabel(field)
    plt.ylabel("frames")
    if plotted:
        plt.legend()
    plt.tight_layout()
    plt.savefig(output)
    plt.close()


def bar_comparison(rows_by_model: dict[str, list[dict]], output: Path):
    labels = list(rows_by_model.keys())
    objects = [summarize_model(rows_by_model[label])["objects_detected"] for label in labels]
    drinks = [summarize_model(rows_by_model[label])["drinks_detected"] for label in labels]
    x = range(len(labels))
    plt.figure(figsize=(8, 5))
    plt.bar([i - 0.18 for i in x], objects, width=0.36, label="objects")
    plt.bar([i + 0.18 for i in x], drinks, width=0.36, label="drinks")
    plt.xticks(list(x), labels)
    plt.ylabel("count")
    plt.title("Detection Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output)
    plt.close()


def timeline(rows_by_model: dict[str, list[dict]], output: Path):
    plt.figure(figsize=(10, 5))
    plotted = False
    for label, rows in rows_by_model.items():
        frames = [row["frame"] for row in rows]
        detections = [1 if row.get("class") else 0 for row in rows]
        if frames:
            plt.plot(frames, detections, label=label, alpha=0.8)
            plotted = True
    plt.title("Temporal Evolution of Object Detections")
    plt.xlabel("frame")
    plt.ylabel("object detected")
    plt.yticks([0, 1])
    if plotted:
        plt.legend()
    plt.tight_layout()
    plt.savefig(output)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Generate experiment summary and plots.")
    parser.add_argument("--baseline", default="logs/baseline.csv")
    parser.add_argument("--finetuned", default="logs/finetuned.csv")
    parser.add_argument("--reports-dir", default="reports")
    args = parser.parse_args()

    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    rows_by_model = {
        "YOLO Base": read_log(Path(args.baseline)),
        "YOLO Fine-Tuned": read_log(Path(args.finetuned)),
    }
    write_model_summary(reports_dir / "summary_baseline.txt", "YOLO Base", rows_by_model["YOLO Base"])
    write_model_summary(reports_dir / "summary_finetuned.txt", "YOLO Fine-Tuned", rows_by_model["YOLO Fine-Tuned"])
    write_combined_summary(reports_dir / "experiment_summary.txt", rows_by_model)
    histogram(rows_by_model, "fps", "FPS Histogram", reports_dir / "fps_comparison.png")
    histogram(rows_by_model, "confidence", "Confidence Histogram", reports_dir / "confidence_comparison.png")
    histogram(rows_by_model, "mouth_bottle_distance", "Mouth-Bottle Distance Histogram", reports_dir / "mouth_bottle_distance.png")
    bar_comparison(rows_by_model, reports_dir / "detection_comparison.png")
    timeline(rows_by_model, reports_dir / "temporal_detections.png")


if __name__ == "__main__":
    main()
